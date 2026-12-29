"""Capture selected authority and cohort divergences before logprob compaction."""

import json
import os
from pathlib import Path

import torch

from qwen35_m4_operator_trace import trace_commit, trace_target_decode, trace_target_extend, trace_target_verify


RIDS = {item for item in os.environ.get("M4_TRACE_RIDS", "").split(",") if item}
TRACE_STEPS = int(os.environ.get("M4_TRACE_STEPS", "1"))


SITES = {
    "m4-numerics-spaced-2": (12, (95793, 95789)),
    "m4-numerics-spaced-6": (12, (95793, 95789)),
    "m4-numerics-spaced-3": (9, (9417, 1141)),
    "m4-numerics-spaced-7": (9, (9417, 1141)),
    "m4-numerics-burst-7": (9, (9417, 1141)),
}


def selected(batch):
    if torch.distributed.get_rank() != 0:
        return
    for i, req in enumerate(batch.reqs):
        if req.rid in RIDS:
            if len(req.output_ids) <= TRACE_STEPS:
                yield i, req, ()
            continue
        site = SITES.get(req.rid)
        if req.rid.startswith("m4-cohort-"):
            index = int(req.rid.rsplit("-", 1)[1])
            if index in (3, 7):
                site = (9, (9417, 1141))
            elif index in (1, 5):
                site = (6, (6027, 12))
        if site is not None and len(req.output_ids) <= site[0] + 1:
            yield i, req, site[1]


def logits_rows(logits, candidates):
    scores, ids = logits.topk(2, dim=-1)
    candidate_scores = logits[:, list(candidates)].tolist() if candidates else [[]] * logits.shape[0]
    return [dict(candidate_scores=pair, top_ids=indices, top_scores=top, raw_argmax=best)
            for pair, indices, top, best in zip(candidate_scores, ids.tolist(), scores.tolist(),
                                                logits.argmax(dim=-1).tolist(), strict=True)]



def committed_state(worker, batch, i, seq_len):
    pool = worker.model_runner.req_to_token_pool
    req_index = batch.req_pool_indices[i:i + 1]
    index = int(pool.translate_mamba_indices(pool.get_mamba_indices(req_index)).item())
    cache = pool.mamba_pool.mamba_cache

    def layer_stats(tensor):
        flat = tensor[:, index].float().flatten(1)
        return torch.stack((flat.sum(-1), flat.square().sum(-1), flat.abs().amax(-1)), -1).tolist()

    kv_tail = pool.req_to_token[int(req_index.item()), max(0, seq_len - 5):seq_len].tolist()
    return dict(seq_len=seq_len, kv_tail_slots=kv_tail,
                conv=[layer_stats(tensor) for tensor in cache.conv],
                recurrent=layer_stats(cache.temporal))


def emit(path, req, candidates, state, rows, **metadata):
    print("M4_NUMERIC " + json.dumps(dict(
        path=path, rid=req.rid, prompt_ids=list(req.origin_input_ids),
        prefix=list(req.output_ids), candidates=candidates, state=state, rows=rows, **metadata,
    )), flush=True)


def decode(worker, batch, forward_batch, logits):
    for i, req, candidates in selected(batch):
        row, = logits_rows(logits[i:i + 1], candidates)
        row["predicted"] = int(logits[i].argmax().item())
        seq_len = int(forward_batch.seq_lens[i].item())
        emit("decode", req, candidates, committed_state(worker, batch, i, seq_len),
             [row], positions=[int(forward_batch.positions[i].item())], width=1)
        if not candidates:
            path = Path(os.environ["M4_NUMERIC_DUMP"]) / req.rid
            path.mkdir(parents=True, exist_ok=True)
            with (path / f"rank{torch.distributed.get_rank():02d}-p{len(req.output_ids):02d}.logits").open("xb") as file:
                torch.save(dict(rid=req.rid, prefix=list(req.output_ids),
                                order=[str(item.rid) for item in batch.reqs],
                                seq_lens=forward_batch.seq_lens.tolist(),
                                positions=forward_batch.positions.tolist(),
                                logits=logits.float().cpu()), file)


def verify_logits(batch, verify_input, logits):
    width = verify_input.draft_token_num
    for i, req, candidates in selected(batch):
        if candidates:
            continue
        start = i * width
        path = Path(os.environ["M4_NUMERIC_DUMP"]) / req.rid
        path.mkdir(parents=True, exist_ok=True)
        with (path / f"rank{torch.distributed.get_rank():02d}-p{len(req.output_ids):02d}-v{width}.logits").open("xb") as file:
            torch.save(dict(rid=req.rid, prefix=list(req.output_ids), width=width,
                            positions=verify_input.positions[start:start + width].tolist(),
                            draft_ids=verify_input.draft_token[start:start + width].tolist(),
                            logits=logits[start:start + width].float().cpu()), file)
    return {i: logits_rows(logits[i * width:(i + 1) * width], candidates)
            for i, _, candidates in selected(batch)}


def verify(worker, batch, verify_input, raw, predict, accept_lens, accept_index, new_seq_lens):
    trace_commit(worker, batch, predict, accept_lens, accept_index, new_seq_lens)
    width = verify_input.draft_token_num
    topk_ids = getattr(verify_input, "topk_index", None)
    topk_p = getattr(verify_input, "topk_p", None)
    mask = verify_input.custom_mask
    for i, req, candidates in selected(batch):
        start = i * width
        accepted = [index for index in accept_index[i].tolist() if index >= 0]
        count = int(accept_lens[i].item())
        assert count == len(accepted), (count, accepted)
        rows = [raw[i][index - start] for index in accepted]
        for row, token, index in zip(rows, predict[accepted].tolist(), accepted, strict=True):
            row.update(predicted=token, node=index - start)
        seq_len = int(new_seq_lens[i].item())
        emit("verify", req, candidates, committed_state(worker, batch, i, seq_len), rows,
             batch_size=len(batch.reqs),
             positions=verify_input.positions[start:start + width].tolist(),
             draft_ids=verify_input.draft_token[start:start + width].tolist(),
             width=width, accepted_drafts=count - 1, committed=count,
             seq_len_before=int(batch.seq_lens[i].item()),
             topk=int(getattr(verify_input, "topk", -1)),
             mask_numel=int(mask.numel()),
             mask=(mask.tolist() if mask.numel() <= 1024 else None),
             draft_topk_ids=(topk_ids[start:start + width].tolist()
                             if topk_ids is not None and topk_ids.numel() else None),
             draft_topk_p=(topk_p[start:start + width].tolist()
                           if topk_p is not None and topk_p.numel() else None))
