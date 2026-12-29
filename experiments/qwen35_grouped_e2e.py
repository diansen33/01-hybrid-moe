import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoTokenizer, Qwen3_5MoeForConditionalGeneration
from transformers.distributed import DistributedConfig


class TokenClock:
    def __init__(self):
        self.prompt = True
        self.times = []

    def put(self, tokens):
        if self.prompt:
            self.prompt = False
        else:
            self.times.append(time.perf_counter())

    def end(self):
        pass


def capacity_workloads(tokenizer, inputs, corpus, device):
    for key in ("debug", "document", "code_review"):
        yield key, inputs[key]

    texts = []
    with (corpus / "chinese/documents.jsonl").open() as source:
        for line in source:
            texts.append(json.loads(line)["text"][:16000])
            if sum(map(len, texts)) >= 20000:
                break
    prompt = "阅读以下资料，概述其中涉及的主要问题与方法。\n\n" + "\n\n".join(texts)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], enable_thinking=False,
        add_generation_prompt=True, tokenize=True, return_dict=False,
    )
    if len(ids) < 4096:
        raise ValueError("Expected at least 4096 tokens of real document input")
    long_ids = ids[:4064] + ids[-32:]
    for batch in (1, 2, 4):
        token_ids = torch.tensor(long_ids, device=device).expand(batch, -1).contiguous()
        yield f"document_4k_batch{batch}", {
            "input_ids": token_ids, "attention_mask": torch.ones_like(token_ids),
        }


@torch.no_grad()
def measure_capacity(model, tokenizer, inputs, corpus, device, out, control, rank, width):
    start_at = os.environ.get("HYBRID_MOE_CAPACITY_START_AT")
    for name, tokens in capacity_workloads(tokenizer, inputs, corpus, device):
        if start_at is not None:
            if name != start_at:
                continue
            start_at = None
        for rep in range(2):
            dist.barrier(device_ids=[rank])
            if rank == 0:
                print("CAPACITY_BEGIN", name, rep, flush=True)
            control["calls"] = 0
            torch.cuda.reset_peak_memory_stats(device)
            free_before, total = torch.cuda.mem_get_info(device)
            clock = TokenClock()
            start = time.perf_counter()
            result = model.generate(**tokens, max_new_tokens=16, min_new_tokens=16,
                                    do_sample=False, synced_gpus=True, streamer=clock)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            free_after, _ = torch.cuda.mem_get_info(device)
            local = torch.tensor([
                torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device),
                total - free_before, total - free_after, control["calls"],
            ], device=device, dtype=torch.int64)
            ranks = torch.empty(width * local.numel(), device=device, dtype=local.dtype)
            dist.all_gather_into_tensor(ranks, local)
            if rank == 0:
                batch, context = tokens["input_ids"].shape
                generated = result[:, context:].tolist()
                row = {
                    "workload": name, "rep": rep, "residency": control["residency"],
                    "batch": batch, "input_tokens": context, "output_ids": generated,
                    "ttft_ms": 1000 * (clock.times[0] - start),
                    "tpot_ms": 1000 * (clock.times[-1] - clock.times[0]) / (len(clock.times) - 1),
                    "output_token_s": sum(map(len, generated)) / elapsed, "elapsed_s": elapsed,
                    "rank_columns": ["peak_allocated_bytes", "peak_reserved_bytes",
                                     "device_used_before_bytes", "device_used_after_bytes", "expert_calls"],
                    "ranks": ranks.view(width, local.numel()).tolist(),
                }
                with (out / "capacity.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row) + "\n")
                print("CAPACITY", json.dumps(row), flush=True)
    if start_at is not None:
        raise ValueError(f"Unknown capacity workload: {start_at}")


def main():
    out = Path(sys.argv[1])
    label = sys.argv[2]
    replica = int(sys.argv[3])
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        width = dist.get_world_size()
        root = Path(__file__).resolve().parents[1]
        checkpoint = Path(sys.argv[4]) if len(sys.argv) > 4 else root / "models/Qwen3.6-35B-A3B"
        config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        plan = {
            f"model.language_model.{module}": "replicate"
            for module in config.text_config.base_model_tp_plan
            if ".experts" not in module
        }
        plan["lm_head"] = "colwise_gather_output"
        from qwen35_grouped_experts import capture, install
        instances = capture()
        model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
            checkpoint, config=config, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="eager", experts_implementation="eager",
            distributed_config=DistributedConfig(tp_size=width, tp_plan=plan, ep_size=width,
                                                 ep_implementation="all_to_all"),
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        corpus = Path("/private/aiinfra/assets/moe-fixed-corpus-v1-20261108")
        with (corpus / "chinese/documents.jsonl").open() as f:
            article = json.loads(f.readline())
        with (corpus / "code/documents.jsonl").open() as f:
            code = json.loads(f.readline())
        requests = {
            "debug": "My Python service sometimes returns duplicate records when a client retries after a timeout. Suggest a concrete database-backed fix.",
            "zh_qa": "为什么同一台双路服务器上，跨 NUMA 的 GPU 通信通常比同一 NUMA 节点内更慢？请用中文举一个例子。",
            "document": "根据资料，概述数学由哪些实际问题发展而来，用中文回答。\n\n" + article["text"][:1600],
            "code_review": "Read this CPython source and explain what _Feature.getOptionalRelease() and getMandatoryRelease() are used for.\n\n" + code["text"][:3500],
        }
        inputs = {
            key: tokenizer.apply_chat_template([{"role":"user","content":prompt}],
                       enable_thinking=False, add_generation_prompt=True, return_tensors="pt",
                       return_dict=True).to(device)
            for key, prompt in requests.items()
        }

        def generate(key, n, clock=None):
            return model.generate(**inputs[key], max_new_tokens=n, min_new_tokens=n,
                                  do_sample=False, synced_gpus=True, streamer=clock)

        residency = sys.argv[5] if len(sys.argv) > 5 else "paired"
        with torch.no_grad():
            control = install(instances, expected_layers=config.text_config.num_hidden_layers,
                              residency=residency)
        if rank == 0:
            print("WEIGHTS", json.dumps(control), flush=True)
        if residency != "paired":
            torch.cuda.empty_cache()
            with torch.no_grad():
                generate("debug", 2)
            measure_capacity(model, tokenizer, inputs, corpus, device, out, control, rank, width)
            return
        rows = []
        grouped_only = os.environ.get("HYBRID_MOE_GROUPED_ONLY") == "1"
        reference_mode = "grouped_bf16" if grouped_only else False
        modes = ("grouped_bf16", True) if grouped_only else (False, True, "grouped_bf16")
        with torch.no_grad():
            for enabled in modes:
                control["enabled"] = enabled
                for key in ("debug", "document", "code_review"):
                    generate(key, 2)
            for rep in range(2):
                for key in ("debug", "document", "code_review"):
                    for enabled in (modes if rep % 2 == 0 else reversed(modes)):
                        control.update(enabled=enabled, calls=0)
                        torch.cuda.synchronize()
                        dist.barrier(device_ids=[rank])
                        torch.cuda.reset_peak_memory_stats(device)
                        clock = TokenClock()
                        start = time.perf_counter()
                        output = generate(key, 16, clock)
                        torch.cuda.synchronize()
                        end = time.perf_counter()
                        local_peak = torch.tensor(
                            [torch.cuda.max_memory_allocated(device),
                             torch.cuda.max_memory_reserved(device)],
                            device=device, dtype=torch.int64,
                        )
                        peaks = torch.empty(width * 2, device=device, dtype=torch.int64)
                        dist.all_gather_into_tensor(peaks, local_peak)
                        n_input = inputs[key]["input_ids"].size(1)
                        ids = output[0, n_input:].tolist()
                        if rank == 0:
                            row = dict(rep=rep, request=key, input_tokens=n_input, w4a16=enabled,
                                       expert_calls=control["calls"], ttft_ms=1000*(clock.times[0]-start),
                                       tpot_ms=1000*(clock.times[-1]-clock.times[0])/(len(ids)-1),
                                       elapsed_s=end-start, ids=ids,
                                       peak_memory_bytes=peaks.view(width, 2).tolist())
                            rows.append(row)
                            print("E2E", json.dumps(row), flush=True)
            quality = []
            for key in ("debug", "document", "code_review"):
                baseline = None
                if rank == 0:
                    baseline = next(row["ids"] for row in rows
                                    if row["request"] == key and row["w4a16"] == reference_mode)
                shared = [baseline]
                dist.broadcast_object_list(shared, src=0)
                continuation = torch.tensor([shared[0]], device=device)
                prefix = inputs[key]["input_ids"]
                ids = torch.cat([prefix, continuation[:, :-1]], dim=-1)
                logits = {}
                for mode in modes:
                    control["enabled"] = mode
                    hidden = model.model.language_model(input_ids=ids, use_cache=False).last_hidden_state
                    logits[mode] = model.lm_head(hidden[:, prefix.size(-1)-1:]).float()
                reference = logits[reference_mode].log_softmax(dim=-1)
                for mode in (candidate for candidate in modes if candidate != reference_mode):
                    candidate = logits[mode].log_softmax(dim=-1)
                    kl = (reference.exp() * (reference-candidate)).sum(dim=-1)
                    actual = candidate.gather(-1, continuation.unsqueeze(-1)).squeeze(-1)
                    base = reference.gather(-1, continuation.unsqueeze(-1)).squeeze(-1)
                    if rank == 0:
                        q = dict(request=key, mode=mode, reference_mode=reference_mode,
                                 top1_agreement=(candidate.argmax(dim=-1)==reference.argmax(dim=-1)).sum().item(),
                                 count=continuation.numel(), mean_kl=kl.mean().item(),
                                 mean_nll_delta=(base-actual).mean().item())
                        quality.append(q)
                        print("QUALITY", json.dumps(q), flush=True)
        if rank == 0:
            (out / "quality.json").write_text(json.dumps(quality, indent=2))
            (out / "e2e.json").write_text(json.dumps(rows, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
