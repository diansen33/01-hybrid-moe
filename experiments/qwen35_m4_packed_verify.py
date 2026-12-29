"""Eager NEXTN chain experiment with packed model rows and uniform commit slots."""

import json
import os
from contextlib import contextmanager
from copy import copy
from time import perf_counter

import torch
import triton
import triton.language as tl


LAYOUT = os.environ.get("M4_PACKED_CONTINUOUS", "0")
PREFLIGHT = os.environ.get("M4_PACKED_PREFLIGHT") == "1"
DIVERGENCE_SITES = json.loads(os.environ.get("M4_PACKED_DIVERGENCE_SITES", "{}"))


_sections = None


@contextmanager
def profile_section(name):
    if _sections is None:
        yield
        return
    started = perf_counter()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    yield
    end.record()
    _sections.append((name, (perf_counter() - started) * 1000, begin, end))


def profile_layout_pair(worker, forward, verify, widths, restore):
    global _sections
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

    from sglang import _hybrid_moe_online as online

    events = online._mtp_events
    tails = verify.retrieve_next_token.clone()
    width = verify.draft_token_num
    mixed = min(widths) < width
    rectangle, compressed = ("T", "P") if mixed else ("N", "P5")
    for trial, arm in enumerate((rectangle, compressed, rectangle, compressed, compressed, rectangle)):
        restore()
        verify.retrieve_next_token.copy_(tails)
        candidate = copy(forward)
        torch.cuda.synchronize()
        started = perf_counter()
        phase_starts = {phase: len(events[phase]) for phase in ("expert", "ep")}
        _sections = [] if trial >= 2 else None
        try:
            if arm == compressed:
                with profile_section("plan"):
                    layout = RaggedVerifyLayout.from_verify_lens(
                        verify_lens_cpu=widths, device=forward.input_ids.device, grid=(sum(widths),))
                    indices = torch.tensor(
                        [row * width + step for row, kept in enumerate(widths) for step in range(kept)],
                        device=forward.input_ids.device, dtype=torch.long)
                with profile_section("gather"):
                    compact_forward(candidate, layout, indices)
            with profile_section("target"):
                result = worker.forward_batch_generation(
                    batch=None, forward_batch=candidate, is_verify=True)
            if arm == compressed:
                finish_forward((widths, indices), verify, result)
            elif mixed:
                with profile_section("chain_tail"):
                    truncate_chain(verify, widths)
            torch.cuda.synchronize()
            total = (perf_counter() - started) * 1000
            if _sections is not None:
                print(("M4_MIXED_PROFILE " if mixed else "M4_FULL_WIDTH_PROFILE ") + json.dumps(dict(
                    trial=trial, arm=arm, rank=torch.distributed.get_rank(),
                    rows=sum(widths) if arm == compressed else len(widths) * width,
                    total_ms=total, moe_device_ms={
                        phase: sum(begin.elapsed_time(end) for begin, end in events[phase][start:])
                        for phase, start in phase_starts.items()
                    }, sections=[
                        (name, host, begin.elapsed_time(end))
                        for name, host, begin, end in _sections],
                )), flush=True)
        finally:
            _sections = None
            for phase, start in phase_starts.items():
                del events[phase][start:]
        del result
    restore()
    verify.retrieve_next_token.copy_(tails)


def scratch_rows(tensor, indices, width):
    # Conv windows can overlap across steps. Read each logical window by stride.
    return torch.stack([tensor[:, index // width, index % width]
                        for index in indices.tolist()], dim=1)


def watch_convolution(worker, indices):
    from sglang.srt.layers.attention.linear import gdn_backend

    original = gdn_backend.causal_conv1d_update
    dispatcher = worker.model_runner.attn_backend.linear_attn_backend.kernel_dispatcher
    recurrent = dispatcher.target_verify
    traces = []
    recurrent_traces = []

    def trace(x, conv, *args, **kwargs):
        rows = x.transpose(1, 2).flatten(0, 1).index_select(0, indices)
        slots = kwargs["conv_state_indices"].tolist()
        state = torch.stack([conv[slot].clone() for slot in slots])
        out = original(x, conv, *args, **kwargs)
        result = out.transpose(1, 2).flatten(0, 1).index_select(0, indices)
        window = kwargs["intermediate_conv_window"]
        saved = torch.stack([window[index // x.shape[-1], index % x.shape[-1]]
                             for index in indices.tolist()])
        traces.append((rows, state, result, saved))
        return out

    gdn_backend.causal_conv1d_update = trace

    def trace_recurrent(**kwargs):
        tokens = kwargs["q"].shape[1]
        inputs = tuple(kwargs[name].reshape(tokens, -1).index_select(0, indices)
                       for name in ("q", "k", "v", "a", "b"))
        state = torch.stack([kwargs["ssm_states"][slot].clone()
                             for slot in kwargs["cache_indices"].tolist()])
        metadata = tuple(kwargs[name].clone() for name in (
            "cache_indices", "query_start_loc", "intermediate_state_indices"))
        output = recurrent(**kwargs)
        recurrent_traces.append(inputs + (state, *metadata, output.flatten(0, 1).index_select(0, indices)))
        return output

    dispatcher.target_verify = trace_recurrent

    def stop():
        gdn_backend.causal_conv1d_update = original
        dispatcher.target_verify = recurrent
        return traces, recurrent_traces

    return stop


def continuous_widths(layout, requests):
    if layout == "1":
        from zlib import crc32

        return tuple(3 + 2 * (crc32(req.rid.encode()) & 1) for req in requests)
    if layout in ("truncate35", "packed35"):
        # IDs end in the launch index. Keep its parity across reorder and drain.
        return tuple(3 + 2 * (int(req.rid.rsplit("-", 1)[1]) % 2) for req in requests)
    return ({"packed5": 5, "uniform4": 4}[layout],) * len(requests)


def truncate_chain(verify, widths):
    tails = verify.retrieve_next_token
    columns = torch.tensor([width - 1 for width in widths], device=tails.device)
    tails.scatter_(1, columns[:, None], -1)


def pack_forward(worker, batch, verify, forward, can_run_graph, topk):
    setting = os.environ.get("M4_PACKED_VERIFY_WIDTHS")
    continuous = LAYOUT != "0"
    if LAYOUT == "native5" or (not setting and not continuous) or batch.forward_mode.is_idle():
        return None
    round_index = getattr(worker, "m4_packed_round", 0)
    if continuous:
        widths = continuous_widths(LAYOUT, batch.reqs)
    else:
        orders = tuple(tuple(map(int, item.split(","))) for item in setting.split(";"))
        if round_index == 2 * len(orders):
            return None
        widths = orders[round_index // 2]
        if len(batch.reqs) != len(widths):
            return None
    width = verify.draft_token_num
    if topk != 1 or can_run_graph or batch.has_grammar or not batch.sampling_info.is_all_greedy:
        raise ValueError("Packed probe requires eager greedy NEXTN with one draft chain")
    if any(not 1 <= n <= width for n in widths):
        raise ValueError(f"Invalid Packed Verify widths {widths} for draft width {width}")
    batch.m4_verify_widths = widths
    selected = []
    if DIVERGENCE_SITES and LAYOUT in ("truncate35", "packed35"):
        seen = getattr(worker, "m4_divergence_seen", set())
        for i, req in enumerate(batch.reqs):
            key = req.rid.rsplit("-", 1)[-1]
            if key not in DIVERGENCE_SITES or key in seen:
                continue
            site = DIVERGENCE_SITES[key]
            if (len(req.output_ids) <= len(site["prefix"])
                    and torch.distributed.get_rank() == 0):
                print("M4_DIVERGENCE_DRAFT " + json.dumps(dict(
                    rid=req.rid, prefix=list(req.output_ids), batch=len(widths),
                    draft=forward.input_ids.reshape(len(widths), width)[i].tolist(),
                )), flush=True)
            dump = os.environ.get("M4_PACKED_STATE_DUMP")
            prefix_len = len(req.output_ids)
            if (dump and len(widths) == 32 and sum(widths) == 128 and prefix_len in site.get("state_prefixes", ())
                    and list(req.output_ids) == site["prefix"][:prefix_len]):
                from pathlib import Path
                from qwen35_m4_operator_trace import cache_snapshot

                length = int(batch.seq_lens[i].item())
                gdn, kv = cache_snapshot(worker, batch, i, 0, length)
                path = Path(dump) / LAYOUT
                path.mkdir(parents=True, exist_ok=True)
                rank = torch.distributed.get_rank()
                with (path / f"{req.rid}-p{prefix_len:02d}-r{rank:02d}.pt").open("xb") as file:
                    torch.save(dict(gdn=gdn, kv=kv, prefix=list(req.output_ids),
                                    draft=forward.input_ids.reshape(len(widths), width)[i].cpu(),
                                    positions=forward.positions.cpu(),
                                    rids=[item.rid for item in batch.reqs]), file)
            if list(req.output_ids) == site["prefix"]:
                if torch.distributed.get_rank() == 0:
                    print(f"M4_DIVERGENCE_PREFIX rid={req.rid} batch={len(widths)} rows={sum(widths)}", flush=True)
                if not dump and len(widths) == 32 and sum(widths) == 128 and len(set(widths)) == 2:
                    selected.append((i, key, site))
        if not selected and LAYOUT == "truncate35":
            return widths, None
    elif LAYOUT == "truncate35":
        return widths, None

    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

    measure_full_width = not continuous and len(widths) == 32 and all(n == width for n in widths)
    if measure_full_width:
        torch.cuda.synchronize()
        plan_started = perf_counter()
    offsets = RaggedVerifyLayout.from_verify_lens(
        verify_lens_cpu=widths, device=forward.input_ids.device, grid=(sum(widths),))
    indices = torch.tensor(
        [request * width + step for request, n in enumerate(widths) for step in range(n)],
        device=forward.input_ids.device, dtype=torch.long)
    if measure_full_width:
        torch.cuda.synchronize()
        plan_ms = (perf_counter() - plan_started) * 1000
    if continuous and not selected:
        compact_forward(forward, offsets, indices)
        worker.m4_packed_round = round_index + 1
        return widths, indices

    pool = worker.model_runner.req_to_token_pool
    kv = worker.model_runner.token_to_kv_pool
    all_slots = forward.out_cache_loc
    buffers = tuple(
        tensor
        for layer in kv.full_attention_layer_id_mapping
        for tensor in kv.get_kv_buffer(layer))
    before_kv = tuple(tensor.index_select(0, all_slots) for tensor in buffers)
    states = pool.get_speculative_mamba2_params_all_layers()
    scratch = (states.intermediate_conv_window[0], states.intermediate_ssm)
    scratch_storage = (pool.mamba_pool._intermediate_conv_window_phys[0], states.intermediate_ssm)
    before_gdn = tuple(tensor[:, :len(widths)].clone() for tensor in scratch_storage)
    state_slots = pool.translate_mamba_indices(pool.get_mamba_indices(batch.req_pool_indices)).long()
    persistent = (states.conv[0], states.temporal)
    before_state = tuple(tensor.index_select(1, state_slots) for tensor in persistent)
    def restore():
        for tensor, previous in zip(buffers, before_kv, strict=True):
            tensor.index_copy_(0, all_slots, previous)
        for tensor, previous in zip(scratch_storage, before_gdn, strict=True):
            tensor[:, :len(widths)].copy_(previous)
        for tensor, previous in zip(persistent, before_state, strict=True):
            tensor.index_copy_(1, state_slots, previous)

    if (not continuous and len(widths) == 32 and round_index == 0
            and os.environ.get("M4_FULL_WIDTH_PROFILE") == "1"):
        profile_layout_pair(worker, forward, verify, widths, restore)

    localize = os.environ.get("M4_PACKED_LOCALIZE") == "1" and round_index == 0
    if localize:
        stop = watch_convolution(worker, indices)
    uniform = copy(forward)
    if measure_full_width:
        torch.cuda.synchronize()
        native_started = perf_counter()
    reference = worker.forward_batch_generation(
        batch=None, forward_batch=uniform, is_verify=True).logits_output
    if measure_full_width:
        torch.cuda.synchronize()
        native_ms = (perf_counter() - native_started) * 1000
    slots = all_slots.index_select(0, indices)
    reference_kv = tuple(tensor.index_select(0, slots) for tensor in buffers)
    reference_gdn = tuple(scratch_rows(tensor, indices, width) for tensor in scratch)
    reference_logits = reference.next_token_logits.index_select(0, indices)
    reference_trace = stop() if localize else None

    restore()
    if localize or selected:
        repeat = worker.forward_batch_generation(
            batch=None, forward_batch=copy(forward), is_verify=True).logits_output
        pairs = [(repeat.next_token_logits.index_select(0, indices), reference_logits)]
        pairs.extend((tensor.index_select(0, slots), saved)
                     for tensor, saved in zip(buffers, reference_kv, strict=True))
        pairs.extend((scratch_rows(tensor, indices, width), saved)
                     for tensor, saved in zip(scratch, reference_gdn, strict=True))
        diffs = torch.stack([torch.count_nonzero(a != b) for a, b in pairs])
        torch.distributed.all_reduce(diffs)
        if torch.distributed.get_rank() == 0:
            print(f"M4_PACKED_AA diffs_logits_kv_layers_conv_ssm={diffs.tolist()}", flush=True)
        if diffs.any().item():
            raise ValueError("Same-prefix rectangular A/A differs")
        restore()
    if selected:
        packed = copy(forward)
        compact_forward(packed, offsets, indices)
        output = worker.forward_batch_generation(
            batch=None, forward_batch=packed, is_verify=True).logits_output
        paired = (output.next_token_logits, reference_logits)
        state_pairs = [
            (tensor.index_select(0, slots), saved)
            for tensor, saved in zip(buffers, reference_kv, strict=True)
        ]
        state_pairs.extend((scratch_rows(tensor, indices, width), saved)
                           for tensor, saved in zip(scratch, reference_gdn, strict=True))
        diffs = torch.stack([torch.count_nonzero(a != b) for a, b in state_pairs])
        torch.distributed.all_reduce(diffs)
        if torch.distributed.get_rank() == 0:
            node = 0
            for i, n in enumerate(widths):
                for target, key, site in selected:
                    if i != target:
                        continue
                    records = []
                    for logits in paired:
                        rows = logits[node:node + n]
                        maxima = rows.amax(dim=-1)
                        records.append(dict(
                            candidates=rows[:, site["candidates"]].tolist(),
                            top_ids=rows.topk(2, dim=-1).indices.tolist(),
                            top_scores=rows.topk(2, dim=-1).values.tolist(),
                            maxima=[torch.where(row == maximum)[0].tolist()
                                    for row, maximum in zip(rows, maxima, strict=True)]))
                    draft = forward.input_ids.reshape(len(widths), width)
                    print("M4_DIVERGENCE " + json.dumps(dict(
                        key=key, rids=[req.rid for req in batch.reqs], prefix=site["prefix"],
                        candidates=site["candidates"], widths=widths, draft_ids=draft.tolist(),
                        indices=indices.tolist(), positions=forward.positions.tolist(),
                        state_diffs=diffs.tolist(), packed=records[0], rectangular=records[1],
                    )), flush=True)
                node += n
        restore()
        worker.m4_divergence_seen = seen | {key for _, key, _ in selected}
        if LAYOUT == "packed35":
            compact_forward(forward, offsets, indices)
            return widths, indices
        return widths, None
    discarded = torch.arange(len(all_slots), device=indices.device)
    discarded = discarded[~torch.isin(discarded, indices)]
    discarded_slots = all_slots.index_select(0, discarded)
    discarded_kv = tuple(tensor.index_select(0, discarded) for tensor in before_kv)
    ref_top1 = reference_logits.argmax(-1)
    timing = None
    if measure_full_width:
        torch.cuda.synchronize()
        timing = (plan_ms, native_ms, perf_counter())
    compact_forward(forward, offsets, indices)
    worker.m4_packed_round = round_index + 1
    trace_pair = (reference_trace, watch_convolution(worker, indices)) if localize else None
    return widths, indices, ref_top1, reference_kv, reference_gdn, discarded_slots, discarded_kv, trace_pair, timing


def compact_forward(forward, offsets, indices):
    # Keep uniform tree and allocation metadata on ScheduleBatch for its native
    # sampler, KV commit, and draft extend. Only forward tensors are compacted.
    forward.m4_packed_layout = offsets
    forward.m4_packed_indices = indices
    forward.input_ids = forward.input_ids.index_select(0, indices)
    forward.positions = forward.positions.index_select(0, indices)
    forward.out_cache_loc = forward.out_cache_loc.index_select(0, indices)
    forward.num_token_non_padded_cpu = len(indices)
    if forward.num_token_non_padded is not None:
        forward.num_token_non_padded = forward.num_token_non_padded.new_full((), len(indices))
    if getattr(forward, "mrope_positions", None) is not None:
        forward.mrope_positions = forward.mrope_positions.index_select(-1, indices)


def attention_metadata(backend, forward, uniform_width):
    with profile_section("attention_metadata"):
        return packed_attention_metadata(backend, forward, uniform_width)


def packed_attention_metadata(backend, forward, uniform_width):
    layout = forward.m4_packed_layout
    if backend.enable_deterministic or backend.dcp_size > 1 or (
            backend.sliding_window_size is not None and backend.sliding_window_size > 0):
        raise ValueError("Packed probe requires the regular non-windowed Triton extend kernel")
    mask = forward.spec_info.custom_mask
    chunks = []
    start = 0
    for prefix, kept in zip(forward.seq_lens.tolist(), layout.verify_lens_cpu, strict=True):
        stride = prefix + uniform_width
        end = start + uniform_width * stride
        chunks.append(mask[start:end].view(uniform_width, stride)[:kept, :prefix + kept].reshape(-1))
        start = end
    return layout.qo_indptr_device, torch.cat(chunks), layout.verify_lens


def scatter_rows(tensor, indices, width):
    return tensor.new_zeros((width, *tensor.shape[1:])).index_copy_(0, indices, tensor)


@triton.jit
def _expand_gdn_rows(
    QKV, A, B, QKV_OUT, A_OUT, B_OUT, OFFSETS,
    WIDTH: tl.constexpr, QKV_COLS: tl.constexpr, GATE_COLS: tl.constexpr, GATE_BLOCK: tl.constexpr,
    QS0: tl.constexpr, QS1: tl.constexpr,
    AS0: tl.constexpr, AS1: tl.constexpr,
    BS0: tl.constexpr, BS1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rect_row = tl.program_id(0)
    request = rect_row // WIDTH
    step = rect_row % WIDTH
    lo = tl.load(OFFSETS + request)
    hi = tl.load(OFFSETS + request + 1)
    packed_row = lo + step
    valid = packed_row < hi
    block = tl.program_id(1)
    col = block * BLOCK + tl.arange(0, BLOCK)
    qkv = tl.load(QKV + packed_row * QS0 + col * QS1, valid & (col < QKV_COLS), 0)
    tl.store(QKV_OUT + rect_row * QKV_COLS + col, qkv, col < QKV_COLS)
    if block == 0:
        gate = tl.arange(0, GATE_BLOCK)
        in_gate = gate < GATE_COLS
        aa = tl.load(A + packed_row * AS0 + gate * AS1, valid & in_gate, 0)
        bb = tl.load(B + packed_row * BS0 + gate * BS1, valid & in_gate, 0)
        tl.store(A_OUT + rect_row * GATE_COLS + gate, aa, in_gate)
        tl.store(B_OUT + rect_row * GATE_COLS + gate, bb, in_gate)


def expand_gdn_rows(qkv, a, b, layout, width):
    rows = len(layout.verify_lens_cpu) * width
    if a.ndim != 2 or qkv.ndim != 2 or a.shape != b.shape:
        raise ValueError("Packed GDN requires 2D QKV and matching gate matrices")
    cols, gates = qkv.shape[1], a.shape[1]
    qkv_out = qkv.new_empty((rows, cols))
    a_out = a.new_empty((rows, gates))
    b_out = b.new_empty((rows, gates))
    with profile_section("gdn_expand"):
        _expand_gdn_rows[(rows, triton.cdiv(cols, 256))](
            qkv, a, b, qkv_out, a_out, b_out, layout.qo_indptr_device,
            width, cols, gates, triton.next_power_of_2(gates), *qkv.stride(), *a.stride(), *b.stride(), 256,
        )
    return qkv_out, a_out, b_out


def finish_forward(packed, verify, output):
    widths, indices, *_ = packed
    if indices is None:  # Rectangular target, identical truncation before sampling.
        truncate_chain(verify, widths)
        return
    logits = output.logits_output
    if logits.next_token_logits.shape[0] != len(indices):
        raise ValueError("Target returned a different number of rows from the packed input")
    width = verify.draft_token_num
    with profile_section("output_restore"):
        logits.next_token_logits = scatter_rows(logits.next_token_logits, indices, len(widths) * width)
        if logits.hidden_states is not None:
            logits.hidden_states = scatter_rows(logits.hidden_states, indices, len(widths) * width)
    with profile_section("chain_tail"):
        truncate_chain(verify, widths)
    if len(packed) > 2 and packed[-1] is not None:
        plan_ms, native_ms, packed_started = packed[-1]
        torch.cuda.synchronize()
        packed_ms = (perf_counter() - packed_started) * 1000 + plan_ms
        print(f"M4_PACKED_FULL_WIDTH rank={torch.distributed.get_rank()} rows={len(indices)} "
              f"native_target_ms={native_ms:.3f} packed_target_total_ms={packed_ms:.3f} "
              f"packed_plan_ms={plan_ms:.3f}", flush=True)
    report_layout = len(packed) > 2 or PREFLIGHT
    if report_layout and torch.distributed.get_rank() == 0:
        print(f"M4_PACKED_VERIFY widths={widths} target_rows={len(indices)} "
              f"gdn_scratch_rows={len(widths) * width}", flush=True)


def check_commit(worker, batch, verify, packed, logits, accept_lens, accept_index):
    if len(packed) == 2:
        if PREFLIGHT:
            widths, _ = packed
            limits = accept_lens.new_tensor(widths)
            if not ((accept_lens >= 1) & (accept_lens <= limits)).all().item():
                raise ValueError("Packed acceptance outside verification widths")
            if torch.distributed.get_rank() == 0:
                print(f"M4_PACKED_PREFLIGHT batch={len(widths)} widths={sorted(set(widths))}", flush=True)
        return
    widths, indices, ref_top1, ref_kv, ref_gdn, discarded, discarded_kv, trace_pair, _ = packed
    width = verify.draft_token_num
    runner = worker.model_runner
    pool, kv = runner.req_to_token_pool, runner.token_to_kv_pool
    rows, steps = indices // width, indices % width
    slots = batch.out_cache_loc.index_select(0, indices)
    states = pool.get_speculative_mamba2_params_all_layers()
    buffers = tuple(
        tensor
        for layer in kv.full_attention_layer_id_mapping
        for tensor in kv.get_kv_buffer(layer))
    current_kv = tuple(tensor.index_select(0, slots) for tensor in buffers)
    scratch = (states.intermediate_conv_window[0], states.intermediate_ssm)
    current_gdn = tuple(scratch_rows(tensor, indices, width) for tensor in scratch)
    row = torch.arange(len(widths), device=indices.device)
    last = accept_index[row, accept_lens.long() - 1].long() - row * width
    keep = torch.tensor(widths, device=indices.device)
    expected_path = row[:, None] * width + torch.arange(accept_index.shape[1], device=indices.device)
    active = torch.arange(accept_index.shape[1], device=indices.device) < accept_lens[:, None]
    if not torch.all((last >= 0) & (last < keep)) or not torch.equal(
            accept_index[active], expected_path[active].to(accept_index.dtype)):
        raise ValueError("Packed Verify accepted a dropped row or a row from another request")
    columns = batch.seq_lens[:, None] + torch.arange(width, device=steps.device)
    mapped = pool.req_to_token[batch.req_pool_indices[:, None], columns]
    if not torch.equal(mapped.reshape(-1).index_select(0, indices).long(), slots.long()):
        raise ValueError("Packed Verify KV request mapping differs from physical write slots")
    state_slots = pool.translate_mamba_indices(pool.get_mamba_indices(batch.req_pool_indices))
    if trace_pair is not None:
        (reference_trace, reference_recurrent), stop = trace_pair
        forward_trace, forward_recurrent = stop()
        trace_diff = torch.stack([
            torch.stack([torch.count_nonzero(a != b) for a, b in zip(ref, got, strict=True)])
            for ref, got in zip(reference_trace, forward_trace, strict=True)])
        expected = scratch_rows(scratch[0], row * width + last, width)
        actual = torch.stack([states.conv[0][:, slot] for slot in state_slots.tolist()], dim=1)
        conv_diff = (actual != expected.to(actual.dtype)).flatten(2).sum(-1)
        torch.distributed.all_reduce(trace_diff)
        torch.distributed.all_reduce(conv_diff)
        recurrent_diff = torch.stack([
            torch.stack([torch.count_nonzero(a != b) for a, b in zip(ref, got, strict=True)])
            for ref, got in zip(reference_recurrent, forward_recurrent, strict=True)])
        torch.distributed.all_reduce(recurrent_diff)
        if torch.distributed.get_rank() == 0:
            print(f"M4_PACKED_CONV input_prefix_output_scratch={trace_diff.tolist()} "
                  f"scatter_diff_by_layer_req={conv_diff.tolist()} "
                  f"slot={state_slots.tolist()} step={last.tolist()} "
                  f"scratch_stride={scratch[0].stride()} dst_stride={states.conv[0].stride()}", flush=True)
            print(f"M4_PACKED_RECURRENT q_k_v_a_b_state_slots_offsets_scratch_slots_output="
                  f"{recurrent_diff.tolist()}", flush=True)
    commit_diffs = [
        torch.count_nonzero(persistent.index_select(1, state_slots.long())
                            != scratch_rows(temporary, row * width + last, width).to(persistent.dtype)).item()
        for persistent, temporary in zip((states.conv[0], states.temporal), scratch, strict=True)
    ]
    checks = [
        sum(torch.count_nonzero(a != b).item() for a, b in zip(current_kv, ref_kv, strict=True)),
        *(torch.count_nonzero(a != b).item() for a, b in zip(current_gdn, ref_gdn, strict=True)),
        torch.count_nonzero(logits.next_token_logits.index_select(0, indices).argmax(-1)
                            != ref_top1).item(),
        sum(torch.count_nonzero(tensor.index_select(0, discarded).view(torch.int16)
                               != previous.view(torch.int16)).item()
            for tensor, previous in zip(buffers, discarded_kv, strict=True)),
        *commit_diffs,
    ]
    counts = torch.tensor(checks, device=indices.device)
    torch.distributed.all_reduce(counts)
    if torch.distributed.get_rank() == 0:
        print(f"M4_PACKED_COMMIT round={worker.m4_packed_round} widths={widths} "
              f"accepted={accept_lens.tolist()} "
              f"diff_kv_conv_ssm_top1_discarded_kv_commit_conv_ssm={counts.tolist()}",
              flush=True)
    if counts.any().item():
        raise ValueError("Packed Verify state or output check failed")
