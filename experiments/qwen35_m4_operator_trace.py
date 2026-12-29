"""Snapshot one Verify request's logical state and target-model boundaries."""

import os
from pathlib import Path
import re
from time import time_ns

import torch


RIDS = {item for item in os.environ.get("M4_TRACE_RIDS", "").split(",") if item}
REQUEST = os.environ.get("M4_TRACE_RID", "m4-cohort-0-burst-5")
POSITION = 6
SCOPE = os.environ.get("M4_TRACE_SCOPE", "")
FULL_BATCH = os.environ.get("M4_TRACE_FULL_BATCH") == "1"
BOUNDARY = re.compile(r"(?:^|\.)layers\.\d+(?:\.\w+){0,2}$")


def wanted(name):
    short = name.rsplit(".", 1)[-1]
    if SCOPE == "norm":
        return short == "norm"
    if SCOPE == "route":
        return bool(re.search(r"layers\.\d+\.mlp$", name))
    return bool(BOUNDARY.search(name)) or short in ("embed_tokens", "norm")


def capture_request(batch, exact_prefix=None):
    directory = os.environ.get("M4_NUMERIC_DUMP")
    if not directory or torch.distributed.get_rank() != 0:
        return None
    for i, req in enumerate(batch.reqs):
        if not (req.rid in RIDS or req.rid == REQUEST):
            continue
        if exact_prefix is None:
            if len(req.output_ids) <= POSITION:
                return Path(directory) / req.rid, i, req
        elif len(req.output_ids) == exact_prefix:
            return Path(directory) / req.rid, i, req
    return None


def gdn_snapshot(worker, batch, i):
    runner = worker.model_runner
    pool = runner.req_to_token_pool
    req_index = batch.req_pool_indices[i:i + 1]
    state_index = pool.translate_mamba_indices(pool.get_mamba_indices(req_index)).long()
    state = pool.mamba_pool.mamba_cache
    return (
        dict(conv=[tensor.index_select(1, state_index).cpu() for tensor in state.conv],
             recurrent=state.temporal.index_select(1, state_index).cpu()),
        state_index,
    )


def cache_snapshot(worker, batch, i, start, end):
    gdn, state_index = gdn_snapshot(worker, batch, i)
    runner = worker.model_runner
    pool = runner.req_to_token_pool
    req_index = batch.req_pool_indices[i:i + 1]
    cache = runner.token_to_kv_pool
    logical_kv = pool.req_to_token[int(req_index.item()), start:end].long()
    return (
        gdn,
        {layer: tuple(tensor.index_select(0, logical_kv).cpu() for tensor in cache.get_kv_buffer(layer))
         for layer in cache.full_attention_layer_id_mapping},
    )


def layer_snapshot(worker, state_index, cache_index):
    state = worker.model_runner.req_to_token_pool.mamba_pool.mamba_cache
    return dict(conv=[tensor[cache_index].index_select(0, state_index).cpu() for tensor in state.conv],
                recurrent=state.temporal[cache_index].index_select(0, state_index).cpu())


def trace_route_batch(worker, batch, verify, run):
    directory = os.environ.get("M4_NUMERIC_DUMP")
    if not directory or torch.distributed.get_rank() != 0 or not len(batch.reqs):
        return run()
    runner = worker.model_runner
    captures = []

    def attach(module, name):
        def after(_, args, output):
            ids = getattr(output, "topk_ids", None)
            if ids is not None:
                captures.append((name, ids.detach().cpu()))
        return module.register_forward_hook(after)

    handles = [attach(module, name) for name, module in runner.model.named_modules()
               if name.endswith(".mlp.topk")]
    try:
        output = run()
    finally:
        for handle in handles:
            handle.remove()
    if not captures:
        return output
    path = Path(directory) / "_route"
    path.mkdir(parents=True, exist_ok=True)
    epoch = time_ns()
    with (path / f"rank00-t{epoch}.full.pt").open("xb") as file:
        torch.save(dict(
            epoch_ns=epoch, batch=len(batch.reqs),
            rows=len(batch.reqs) * verify.draft_token_num,
            width=int(verify.draft_token_num), seq_lens=batch.seq_lens.tolist(),
            rids=[str(item.rid) for item in batch.reqs], layers=captures,
        ), file)
    return output


def trace_target_verify(worker, batch, verify, forward):
    def run():
        return worker.forward_batch_generation(batch=None, forward_batch=forward, is_verify=True)

    if SCOPE == "route" and FULL_BATCH:
        return trace_route_batch(worker, batch, verify, run)

    target = capture_request(batch)
    if target is None:
        return run()
    path, i, req = target
    runner = worker.model_runner
    width = verify.draft_token_num
    start, end = i * width, (i + 1) * width
    rows = len(batch.reqs) * width
    rank = torch.distributed.get_rank()
    prefix = list(req.output_ids)
    lengths = batch.seq_lens.tolist()
    state_before, kv_before = cache_snapshot(worker, batch, i, 0, lengths[i])
    forward_inputs = dict(
        request_order=[str(item.rid) for item in batch.reqs], seq_lens=lengths,
        target_row=i, width=width,
        input_ids=forward.input_ids.tolist(), positions=forward.positions.tolist(),
        draft_ids=verify.draft_token.tolist(), draft_positions=verify.positions.tolist(),
        custom_mask=verify.custom_mask.cpu().clone(),
        retrieve_index=verify.retrieve_index.cpu(),
        retrieve_next_token=verify.retrieve_next_token.cpu(),
        retrieve_next_sibling=verify.retrieve_next_sibling.cpu(),
    )
    captures = []

    def record(name, tensors):
        values = {}
        for label, tensor in tensors:
            if isinstance(tensor, torch.Tensor) and tensor.ndim and tensor.shape[0] == rows:
                values[label] = tensor[start:end].detach().clone()
        if values:
            captures.append((name, values))

    def attach(module, name):
        def before(_, args, kwargs):
            record(name + ":in", list(enumerate(args)) + list(kwargs.items()))

        def after(_, args, output):
            if hasattr(output, "topk_ids"):
                values = (("ids", output.topk_ids), ("weights", output.topk_weights))
            else:
                values = enumerate(output if isinstance(output, tuple) else (output,))
            record(name + ":out", values)

        return (module.register_forward_pre_hook(before, with_kwargs=True),
                module.register_forward_hook(after))

    handles = [handle for name, module in runner.model.named_modules()
               if BOUNDARY.search(name) or name.rsplit(".", 1)[-1] in ("embed_tokens", "norm", "lm_head")
               for handle in attach(module, name)]
    try:
        output = run()
        record("target_logits:out", [(0, output.logits_output.next_token_logits)])
    finally:
        for handle in handles:
            handle.remove()

    path.mkdir(parents=True, exist_ok=True)
    with (path / f"rank{rank:02d}-p{len(prefix):02d}.pt").open("xb") as file:
        torch.save(dict(
            rid=req.rid, prompt=list(req.origin_input_ids), prefix=prefix, rank=rank,
            inputs=forward_inputs, state_before=state_before, kv_before=kv_before,
            captures=[(name, {label: value.cpu() for label, value in tensors.items()})
                      for name, tensors in captures],
        ), file)
    return output


def module_hooks(runner, captures, rows, take):
    def record(name, tensors):
        values = {}
        for label, tensor in tensors:
            if isinstance(tensor, torch.Tensor) and tensor.ndim and tensor.shape[0] == rows:
                values[label] = take(tensor)
        if values:
            captures.append((name, values))

    def attach(module, name):
        def before(_, args, kwargs):
            record(name + ":in", list(enumerate(args)) + list(kwargs.items()))

        def after(_, args, output):
            if hasattr(output, "topk_ids"):
                values = (("ids", output.topk_ids), ("weights", output.topk_weights))
            else:
                values = enumerate(output if isinstance(output, tuple) else (output,))
            record(name + ":out", values)

        return (module.register_forward_pre_hook(before, with_kwargs=True),
                module.register_forward_hook(after))

    handles = []
    for name, module in runner.model.named_modules():
        if wanted(name):
            handles.extend(attach(module, name))
    return handles


def state_hooks(worker, state_index, states):
    runner = worker.model_runner

    def attach_state(module, cache_index):
        def after(_, args, output):
            states.append(dict(layer=module.layer_id, cache_index=cache_index,
                               **layer_snapshot(worker, state_index, cache_index)))
        return module.register_forward_hook(after)

    linear_ids = sorted(module.layer_id for name, module in runner.model.named_modules()
                        if re.search(r"(?:^|\.)layers\.\d+\.linear_attn$", name))
    linear_index = {layer_id: index for index, layer_id in enumerate(linear_ids)}
    return [attach_state(module, linear_index[module.layer_id])
            for name, module in runner.model.named_modules()
            if re.search(r"(?:^|\.)layers\.\d+\.linear_attn$", name)]


def trace_target_extend(worker, batch, forward, run):
    target = capture_request(batch)
    if target is None:
        return run()
    path, i, req = target
    runner = worker.model_runner
    start = int(forward.extend_start_loc[i].item())
    end = start + int(forward.extend_seq_lens[i].item())
    seq_len = int(forward.seq_lens[i].item())
    num_tokens = forward.input_ids.shape[0]
    rank = torch.distributed.get_rank()
    state_before, state_index = gdn_snapshot(worker, batch, i)
    forward_inputs = dict(
        request_order=[str(item.rid) for item in batch.reqs],
        seq_lens=forward.seq_lens.tolist(),
        extend_start_loc=forward.extend_start_loc.tolist(),
        extend_seq_lens=forward.extend_seq_lens.tolist(),
        target_row=i, target_start=start, target_end=end, seq_len=seq_len,
        input_ids=forward.input_ids.tolist(), positions=forward.positions.tolist(),
        target_input_ids=forward.input_ids[start:end].tolist(),
        target_positions=forward.positions[start:end].tolist(),
    )
    captures, states = [], []

    def take(tensor):
        return tensor[start:end].detach().clone().cpu()

    handles = module_hooks(runner, captures, num_tokens, take)
    handles.extend(state_hooks(worker, state_index, states))
    try:
        output = run()
        logits = output.logits_output.next_token_logits
        if logits is not None and logits.shape[0] == num_tokens:
            captures.append(("m4_logits:out", {"last": logits[end - 1].float().cpu()}))
        elif logits is not None and logits.shape[0] == 1:
            captures.append(("m4_logits:out", {"last": logits[0].float().cpu()}))
    finally:
        for handle in handles:
            handle.remove()

    path.mkdir(parents=True, exist_ok=True)
    with (path / f"rank{rank:02d}-p{len(req.output_ids):02d}-s{seq_len:04d}.extend").open("xb") as file:
        torch.save(dict(
            rid=req.rid, prompt=list(req.origin_input_ids), prefix=list(req.output_ids), rank=rank,
            inputs=forward_inputs, state_before=state_before, states=states,
            captures=[(name, {label: value.cpu() for label, value in tensors.items()})
                      for name, tensors in captures],
        ), file)
    return output


def trace_target_decode(worker, batch, forward, run):
    target = capture_request(batch)
    if target is None:
        return run()
    path, i, req = target
    runner = worker.model_runner
    rows = forward.input_ids.shape[0]
    rank = torch.distributed.get_rank()
    state_before, state_index = gdn_snapshot(worker, batch, i)
    forward_inputs = dict(
        request_order=[str(item.rid) for item in batch.reqs],
        seq_lens=forward.seq_lens.tolist(), target_row=i,
        input_ids=forward.input_ids.tolist(), positions=forward.positions.tolist(),
        target_input_id=int(forward.input_ids[i].item()),
        target_position=int(forward.positions[i].item()),
    )
    captures, states = [], []

    def take(tensor):
        return tensor[i:i + 1].detach().clone().cpu()

    handles = module_hooks(runner, captures, rows, take)
    handles.extend(state_hooks(worker, state_index, states))
    try:
        output = run()
        logits = output.logits_output.next_token_logits
        if logits is not None:
            captures.append(("m4_logits:out", {"row": logits[i].float().cpu()}))
    finally:
        for handle in handles:
            handle.remove()

    path.mkdir(parents=True, exist_ok=True)
    with (path / f"rank{rank:02d}-p{len(req.output_ids):02d}-s{int(forward.seq_lens[i]):04d}.decode").open("xb") as file:
        torch.save(dict(
            rid=req.rid, prompt=list(req.origin_input_ids), prefix=list(req.output_ids), rank=rank,
            inputs=forward_inputs, state_before=state_before, states=states,
            captures=[(name, {label: value.cpu() for label, value in tensors.items()})
                      for name, tensors in captures],
        ), file)
    return output


def trace_commit(worker, batch, predict, accept_lens, accept_index, new_seq_lens):
    target = capture_request(batch)
    if target is None:
        return
    path, i, req = target
    rank = torch.distributed.get_rank()
    before, after = int(batch.seq_lens[i].item()), int(new_seq_lens[i].item())
    accepted = accept_index[i, :int(accept_lens[i].item())].long()
    state, kv = cache_snapshot(worker, batch, i, before, after)
    with (path / f"rank{rank:02d}-p{len(req.output_ids):02d}.commit").open("xb") as file:
        torch.save(dict(before=before, after=after, accepted=accepted.tolist(),
                        emitted=predict[accepted].tolist(), state=state, kv=kv), file)
