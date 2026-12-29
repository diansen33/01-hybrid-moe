"""Experimental expert execution on the SGLang BF16 EP path."""

import copy
import json
import os
from collections import defaultdict
from statistics import mean, median
from time import perf_counter_ns, time_ns

import torch
import torch.nn.functional as F


_combine_groups = None
_mtp_events = None
_pair = os.environ.get("M4_PAIR_VERIFY") == "1"
_ep_shapes = None
# The synchronous worker and target worker share this process and host clock.
_host_stages = {}
comm_probe = os.environ.get("M4_COMM_PROBE") == "1"
comm_probe_min_rows = int(os.environ.get("M4_COMM_PROBE_MIN_ROWS", "384"))
comm_probe_round = 0
comm_probe_state = None
request_budget = os.environ.get("M4_REQUEST_BUDGET") == "1"
request_budget_round = 0
cohort_mode = os.environ.get("M4_REQUEST_COHORT", "0")
cohort_enabled = cohort_mode not in ("", "0")
cohort_steps = tuple(int(step) for step in os.environ.get("M4_COHORT_STEPS", "1,4").split(","))
cohort_round = 0
cohort_pin = None
cohort_fixed = {}
cohort_first_seen = {}
cohort_fixed_exec = {}
cohort_fixed_bad = None
cohort_fixed_checked = False
m4_numerics = None
if os.environ.get("M4_NUMERIC_PROBE") == "1":
    import qwen35_m4_numerics as m4_numerics


def request_candidate_scores(window, candidates, costs):
    estimates = {}
    for step in candidates:
        # Narrow Verify rounds cannot tell how many later drafts would pass.
        observed = [min(taken, step) for width, taken in window if width >= step]
        if observed and costs[step]:
            _, verify_ms, expert_ms, _ = map(median, zip(*costs[step][-8:]))
            commits = 1 + mean(observed)
            estimates[step] = dict(samples=len(observed), commits=commits,
                                   score=commits / max(verify_ms, expert_ms, 0.001))
    return estimates


class MtpBudget:
    @classmethod
    def from_config(cls, path):
        if path is None:
            return None
        with open(path) as config:
            mode = json.load(config).get("mtp_budget_mode")
        return cls(mode) if mode is not None else None

    def __init__(self, mode):
        if mode not in {"fixed", "acceptance", "expert", "communication"}:
            raise ValueError(f"Unknown MTP budget mode: {mode}")
        self.mode = mode
        self.samples = defaultdict(lambda: defaultdict(list))
        self.req_history = defaultdict(list)
        self.req_choice = {}
        self.batch = None
        self.logical_bs = None
        self.phase = None
        self.current_pin = None
        self.dispatched_batch = None

    def verify(self, operation, batch, **kwargs):
        global _mtp_events, _ep_shapes, comm_probe_round, comm_probe_state
        events = defaultdict(list)
        _mtp_events = events
        _ep_shapes = defaultdict(int) if _pair else None
        self.batch = batch
        if _pair:
            batch.m4_verify_widths = None
        if comm_probe:
            comm_probe_round += 1
            comm_probe_state = dict(round=comm_probe_round, flat=[], hier=[], layers=0,
                                    rows=0, tensor_bytes=0)
        try:
            result = timed_mtp_phase("verify", operation, batch, **kwargs)
        finally:
            self.ep_shapes = _ep_shapes
            _ep_shapes = None
            _mtp_events = None
        self.events = events
        return result

    def observe(self, worker, accepted, batch_size):
        from sglang.srt.distributed import get_tp_group

        events = self.events
        verify = events["verify"][-1]
        verify[1].synchronize()
        phase_ms = torch.tensor([
            sum(start.elapsed_time(end) for start, end in events[phase])
            for phase in ("verify", "expert", "ep")
        ], dtype=torch.float32, device="cpu")
        tp = get_tp_group()
        if _pair:
            per_rank = [torch.empty_like(phase_ms) for _ in tp.ranks]
            torch.distributed.all_gather(per_rank, phase_ms, group=tp.cpu_group)
            phase_ms, slowest = torch.stack(per_rank).max(dim=0)
        else:
            torch.distributed.all_reduce(phase_ms, op=torch.distributed.ReduceOp.MAX,
                                         group=tp.cpu_group)
        verify_ms, expert_ms, ep_ms = phase_ms.tolist()
        current = worker.speculative_num_steps
        controller = worker.adaptive_controller
        if cohort_enabled and self.logical_bs is not None:
            batch_size = self.logical_bs
        history = self.samples[batch_size]
        probed = comm_probe_state is not None and comm_probe_state["layers"] > 0
        if not probed:
            history[current].append((1 + sum(accepted) / len(accepted), verify_ms, expert_ms, ep_ms))
        slot = controller.params._route(batch_size) if controller is not None else None
        scores = {}
        estimates = {}
        unmeasured = None
        if slot is not None and (self.mode != "acceptance" or _pair):
            candidates = slot.candidate_steps
            for step in candidates:
                window = history[step][-8:]
                if window:
                    commits, verify_cost, expert_cost, ep_cost = map(median, zip(*window))
                    with_ep = commits / max(verify_cost, expert_cost, 0.001)
                    without_ep = commits / max(verify_cost - ep_cost, expert_cost, 0.001)
                    scores[step] = with_ep if self.mode == "communication" else without_ep
                    if _pair:
                        estimates[step] = dict(samples=len(window), commits=commits,
                                               verify_ms=verify_cost, expert_ms=expert_cost,
                                               ep_ms=ep_cost, with_ep=with_ep, without_ep=without_ep)
            unmeasured = next((step for step in candidates if step not in scores), None)
        if not probed:
            if self.mode == "acceptance":
                controller.on_verify_complete(accepted, batch_size)
            elif self.mode != "fixed":
                slot.current_steps = unmeasured if unmeasured is not None else max(scores, key=scores.get)
                controller.activate_step_by_batch(batch_size)
        probe = None
        if probed:
            probe = comm_probe_record(tp, current, batch_size)
            if tp.rank_in_group == 0:
                print("M4_COMM_PROBE " + json.dumps(probe), flush=True)
        verified_rids = [str(req.rid) for req in self.batch.reqs] if self.batch is not None else []
        widths = self.batch.m4_verify_widths if _pair else None
        if request_budget:
            self.log_request_budget(tp, accepted, current, history, slot, batch_size)
        if tp.rank_in_group == 0:
            next_steps = slot.current_steps if slot is not None else current
            if _pair:
                print("M4_PAIR " + json.dumps(dict(
                    epoch_ns=time_ns(), mode=self.mode, batch=batch_size, steps=current,
                    next=next_steps, accepted=accepted, verify_ms=verify_ms, expert_ms=expert_ms,
                    ep_ms=ep_ms, slowest_ranks=[tp.ranks[i] for i in slowest.tolist()],
                    rids=verified_rids, widths=widths,
                    host_stages_ns=_host_stages,
                    sample_next=unmeasured if self.mode != "acceptance" else None, estimates=estimates,
                    probe=probe,
                    combine=[dict(path=path, rows=rows, tensor_bytes=size, calls=calls)
                             for (path, rows, size), calls in self.ep_shapes.items()],
                )), flush=True)
            print(f"M4_BUDGET mode={self.mode} batch={batch_size} steps={current} "
                  f"next={next_steps} accepted={accepted} verify_ms={verify_ms:.3f} "
                  f"expert_ms={expert_ms:.3f} ep_ms={ep_ms:.3f}", flush=True)

    def log_request_budget(self, tp, accepted, executed, history, slot, batch_size):
        global request_budget_round, cohort_fixed_bad
        request_budget_round += 1
        batch = self.batch
        skip = batch is None or batch.forward_mode.is_idle()
        self.batch = None
        if skip:
            return
        reqs = batch.reqs
        if len(reqs) != len(accepted):
            raise ValueError(f"Request/batch length mismatch {len(reqs)} != {len(accepted)}")
        candidates = slot.candidate_steps if slot is not None else []
        counts = defaultdict(int)
        unscored = 0
        rows = []
        assigned = self.current_pin
        phase = self.phase
        for req, taken in zip(reqs, accepted):
            rid = str(req.rid)
            self.req_history[rid].append((executed, int(taken)))
            window = self.req_history[rid][-8:]
            estimates = request_candidate_scores(window, candidates, history)
            chosen = (max(estimates, key=lambda step: estimates[step]["score"])
                      if candidates and len(estimates) == len(candidates) else None)
            if chosen is None:
                unscored += 1
            else:
                counts[chosen] += 1
            if cohort_enabled:
                if phase == "fixed":
                    cohort_fixed_exec[rid] = executed
                    if executed != assigned and cohort_fixed_bad is None:
                        cohort_fixed_bad = dict(rid=rid, assigned=assigned, executed=executed,
                                                round=request_budget_round)
                elif chosen is not None:
                    self.req_choice[rid] = chosen
            rows.append((rid, chosen, int(taken), len(window), estimates))
        if tp.rank_in_group != 0:
            return
        for rid, chosen, taken, samples, estimates in rows:
            print("M4_REQ_STEP " + json.dumps(dict(
                round=request_budget_round, rid=rid, chosen=chosen, executed=executed,
                assigned=assigned, phase=phase, accepted=taken, own_samples=samples,
                estimates=estimates)), flush=True)
        print("M4_REQ_BUDGET " + json.dumps(dict(
            round=request_budget_round, epoch_ns=time_ns(), batch=batch_size, executed=executed,
            assigned=assigned, phase=phase,
            chosen_counts=dict(sorted(counts.items())), unscored=unscored,
            differing=sum(count for step, count in counts.items() if step != executed))),
            flush=True)


def _cohort_clone(batch, indices):
    clone = copy.copy(batch)
    clone.sampling_info = copy.copy(batch.sampling_info)
    if batch.spec_info is not None:
        clone.spec_info = copy.copy(batch.spec_info)
    clone.filter_batch(keep_indices=indices)
    return clone


def cohort_pin_step(worker):
    global cohort_pin
    step = cohort_pin
    if step is None:
        return False
    cohort_pin = None
    controller = worker.adaptive_controller
    if controller is None:
        raise RuntimeError("M4_REQUEST_COHORT pinned a step without an adaptive controller")
    controller._activate(step)
    return True


def cohort_dispatch(sched, running_batch):
    global cohort_round, cohort_pin, cohort_fixed_checked
    if not cohort_enabled:
        batch = sched.update_running_batch(running_batch)
        return batch, (batch if not batch.is_empty() else None)
    if sched.enable_overlap or sched.require_mlp_sync:
        raise RuntimeError("M4_REQUEST_COHORT requires the synchronous non-DP scheduler")
    worker = sched.model_worker
    budget = getattr(worker, "mtp_budget", None)
    controller = getattr(worker, "adaptive_controller", None)
    if budget is None or controller is None:
        raise RuntimeError("M4_REQUEST_COHORT requires the adaptive MTP budget")
    if running_batch.decoding_reqs is not None or running_batch.has_grammar:
        raise RuntimeError("M4_REQUEST_COHORT does not support mixed chunked prefill or grammar")
    if running_batch.sampling_info.penalizer_orchestrator.is_required:
        raise RuntimeError("M4_REQUEST_COHORT does not support penalizers")
    reqs = running_batch.reqs
    alive = [index for index, req in enumerate(reqs) if not req.finished()]
    if not alive:
        batch = sched.update_running_batch(running_batch)
        return batch, (batch if not batch.is_empty() else None)

    cohort_round += 1
    logical_bs = len(alive)
    budget.logical_bs = logical_bs
    steps = {}
    phases = {}
    for index in alive:
        rid = str(reqs[index].rid)
        cohort_first_seen.setdefault(rid, cohort_round)
        if rid.startswith("m4-cohort-1-"):
            if rid not in cohort_fixed:
                cohort_fixed[rid] = cohort_steps[len(cohort_fixed) % len(cohort_steps)]
            steps[index] = cohort_fixed[rid]
            phases[index] = "fixed"
        else:
            own = budget.req_choice.get(rid)
            steps[index] = (own if own is not None
                            else controller.params._route(logical_bs).current_steps)
            phases[index] = "score"

    phase = phases[alive[0]]
    if phase == "score" and not cohort_fixed_checked:
        cohort_fixed_checked = True
        missing = [step for step in cohort_steps if step not in cohort_fixed_exec.values()]
        if cohort_fixed_bad is not None or missing:
            raise RuntimeError(
                "M4_REQUEST_COHORT fixed-phase acceptance failed: "
                f"first={cohort_fixed_bad} missing_steps={missing}")

    groups = {}
    for index in alive:
        groups.setdefault((phases[index], steps[index]), []).append(index)
    head = (phases[alive[0]], steps[alive[0]])
    sub_indices = groups[head]
    rest_indices = [index for index in alive if index not in set(sub_indices)]

    sub = _cohort_clone(running_batch, sub_indices)
    rest = _cohort_clone(running_batch, rest_indices)
    budget.phase = phase
    budget.current_pin = head[1]
    cohort_pin = head[1]
    budget.dispatched_batch = sub
    prepared = sched.update_running_batch(sub)
    if len(alive) < len(reqs) or len(prepared.reqs) < len(sub_indices):
        rest.batch_is_full = False
    if prepared.is_empty():
        cohort_pin = None
        budget.dispatched_batch = None
        return rest, None

    if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
        assigned = {str(reqs[index].rid): steps[index] for index in alive}
        detail = [
            dict(rid=str(req.rid), step=assigned[str(req.rid)],
                 prompt_len=len(req.origin_input_ids),
                 seq_len=int(prepared.seq_lens[pos]), output_len=len(req.output_ids),
                 kv_committed_len=int(req.kv_committed_len),
                 decode_batch_idx=int(req.decode_batch_idx),
                 wait_rounds=cohort_round - cohort_first_seen[str(req.rid)])
            for pos, req in enumerate(prepared.reqs)
        ]
        print("M4_COHORT " + json.dumps(dict(
            round=cohort_round, epoch_ns=time_ns(), phase=phase, step=head[1],
            logical_bs=logical_bs, sub_bs=len(prepared.reqs), rest_bs=len(rest.reqs),
            padding=logical_bs - len(prepared.reqs), full=bool(rest.batch_is_full),
            rows=len(prepared.reqs) * (head[1] + 1), reqs=detail)), flush=True)
    return rest, prepared


def cohort_reattach(sched, sub):
    global cohort_pin
    if not cohort_enabled:
        return
    budget = getattr(sched.model_worker, "mtp_budget", None)
    if budget is None or budget.dispatched_batch is None:
        return
    if sub is not budget.dispatched_batch:
        raise RuntimeError("M4_REQUEST_COHORT dispatched batch changed before result processing")
    budget.dispatched_batch = None
    cohort_pin = None
    dispatched = len(sub.reqs)
    sub.filter_batch()
    freed = len(sub.reqs) < dispatched
    rest = sched.running_batch
    if sub.is_empty():
        if freed:
            rest.batch_is_full = False
        return
    if rest.is_empty():
        sched.running_batch = sub
    else:
        rest.merge_batch(sub)
        sched.running_batch = rest
    if freed:
        sched.running_batch.batch_is_full = False


def fixed_pair_budget():
    return MtpBudget("fixed") if _pair else None


def comm_probe_record(tp, steps, batch_size):
    state = comm_probe_state
    flat = sum(start.elapsed_time(end) for start, end in state["flat"])
    hier = sum(start.elapsed_time(end) for start, end in state["hier"])
    row = torch.tensor([flat, hier], dtype=torch.float32, device="cpu")
    per_rank = [torch.empty_like(row) for _ in tp.ranks]
    torch.distributed.all_gather(per_rank, row, group=tp.cpu_group)
    stack = torch.stack(per_rank)
    flat_rank = [round(value, 3) for value in stack[:, 0].tolist()]
    hier_rank = [round(value, 3) for value in stack[:, 1].tolist()]
    slowest_flat = max(range(len(flat_rank)), key=flat_rank.__getitem__)
    slowest_hier = max(range(len(hier_rank)), key=hier_rank.__getitem__)
    return dict(round=state["round"], order="flat-first" if state["round"] % 2 else "hier-first",
                steps=steps, batch=batch_size, rows=state["rows"],
                tensor_bytes=state["tensor_bytes"], layers=state["layers"],
                flat_ms=flat_rank[slowest_flat], hier_ms=hier_rank[slowest_hier],
                delta_median_ms=round(median([h - f for f, h in zip(flat_rank, hier_rank)]), 3),
                slowest_flat_rank=tp.ranks[slowest_flat],
                slowest_hier_rank=tp.ranks[slowest_hier],
                rank_flat_ms=flat_rank, rank_hier_ms=hier_rank)


def timed_mtp_phase(phase, operation, *args, **kwargs):
    if _mtp_events is None:
        return operation(*args, **kwargs)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = operation(*args, **kwargs)
    end.record()
    _mtp_events[phase].append((start, end))
    return result


def mtp_trace(worker, stage, event):
    if _pair and torch.distributed.get_rank() == 0:
        if event == "begin" and stage in ("draft", "draft_prefill"):
            _host_stages.clear()
        _host_stages[f"{stage}_{event}"] = perf_counter_ns()
    if os.environ.get("HYBRID_MOE_MTP_STAGE_TRACE") != "1":
        return
    attr = "_hybrid_mtp_" + stage
    iteration = getattr(worker, attr, 0)
    if event == "begin":
        iteration += 1
        setattr(worker, attr, iteration)
    if iteration <= 2:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        print(f"HYBRID_MTP_STAGE rank={rank} stage={stage} event={event} iter={iteration}",
              flush=True)


def hierarchical_combine(layer, output, flat_reduce):
    """Combine replicated-token EP partial sums across the two measured NUMA domains."""
    hierarchical = (
        os.environ.get("HYBRID_MOE_ONLINE_HIER_COMBINE") == "1"
        and output.size(0) >= int(os.environ.get("HYBRID_MOE_HIER_MIN_TOKENS", "384"))
        and (not _pair or _ep_shapes is not None)
    )
    if _ep_shapes is not None:
        shape = ("hier" if hierarchical else "flat", output.size(0),
                 output.numel() * output.element_size())
        _ep_shapes[shape] += 1
    if comm_probe and comm_probe_state is not None and output.size(0) >= comm_probe_min_rows:
        return probe_combine(layer, output, flat_reduce)
    if not hierarchical:
        return flat_reduce(output)
    return hier_combine(layer, output)


def probe_combine(layer, output, flat_reduce):
    """Time flat and hierarchical merge on the same tensor, alternating the order per round."""
    state = comm_probe_state
    state["rows"] = output.size(0)
    state["tensor_bytes"] = output.numel() * output.element_size()
    buffer = output.clone()
    flat_start = torch.cuda.Event(enable_timing=True)
    flat_end = torch.cuda.Event(enable_timing=True)
    hier_start = torch.cuda.Event(enable_timing=True)
    hier_end = torch.cuda.Event(enable_timing=True)

    def run_flat():
        flat_start.record()
        result = flat_reduce(output)
        flat_end.record()
        return result

    def run_hier():
        hier_start.record()
        hier_combine(layer, buffer, announce=False)
        hier_end.record()

    if state["round"] % 2:
        merged = run_flat()
        run_hier()
    else:
        run_hier()
        merged = run_flat()
    state["flat"].append((flat_start, flat_end))
    state["hier"].append((hier_start, hier_end))
    state["layers"] += 1
    return merged


def hier_combine(layer, output, announce=True):
    global _combine_groups
    from sglang.srt.distributed import get_moe_ep_group, get_tp_group

    ranks = list(range(16))
    dist = torch.distributed
    if (dist.get_world_size() != len(ranks)
            or get_tp_group().ranks != ranks or get_moe_ep_group().ranks != ranks):
        raise RuntimeError("Hierarchical combine requires the measured physical EP16/TP16 rank order")
    if _combine_groups is None:
        _combine_groups = (
            dist.new_group(ranks[:8], backend="nccl"),
            dist.new_group(ranks[8:], backend="nccl"),
            dist.new_group([0, 8], backend="nccl"),
        )
    rank = dist.get_rank()
    domain = _combine_groups[rank // 8]
    leader = (rank // 8) * 8
    result = output.contiguous()
    dist.reduce(result, dst=leader, group=domain)
    if rank == leader:
        dist.all_reduce(result, group=_combine_groups[2])
    dist.broadcast(result, src=leader, group=domain)
    if announce:
        record(layer, "hierarchical_combine", result.size(0))
    return result


def record(layer, key, rows):
    attr = "_hybrid_" + key + "_calls"
    count = getattr(layer, attr, 0) + 1
    setattr(layer, attr, count)
    if count == 1 or count % 64 == 0:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        print("HYBRID_MOE_TRIGGER " + json.dumps({
            "mechanism": key, "layer": layer.layer_id, "rank": rank,
            "calls": count, "rows": rows,
        }), flush=True)


def overlap_enabled(layer, tokens):
    return (os.environ.get("HYBRID_MOE_ONLINE_OVERLAP") == "1"
            and layer.shared_expert is not None
            and tokens >= int(os.environ.get("HYBRID_MOE_OVERLAP_MIN_TOKENS", "384")))


@torch.no_grad()
def grouped_forward(layer, dispatch, config, mode):
    from qwen35_grouped_experts import grouped, grouped_bf16
    from qwen35_w4a16 import quantize

    x = dispatch.hidden_states
    # forward_oot has checked the loaded w13 layout. The runner's generic
    # gate_up_interleaved default is independent of that weight layout.
    if (x.dtype != torch.bfloat16 or config.activation != "silu" or not config.is_gated
            or config.no_combine or config.apply_router_weight_on_input
            or getattr(config, "swiglu_limit", None) is not None
            or getattr(layer, "w13_weight_bias", None) is not None
            or getattr(layer, "w2_weight_bias", None) is not None):
        raise ValueError("Unsupported model configuration for the online grouped expert path")

    topk = dispatch.topk_output
    tokens, slots = torch.where(topk.topk_ids >= 0)
    if not tokens.numel():
        return torch.zeros_like(x)
    experts = topk.topk_ids[tokens, slots]
    order = experts.argsort()
    tokens, slots = tokens[order], slots[order]
    counts = torch.bincount(experts.to(torch.int64),
                            minlength=layer.w13_weight.size(0)).tolist()
    descriptors = []
    start = 0
    bm, bn = 16, 32
    for expert, count in enumerate(counts):
        end = start + count
        descriptors.extend((expert, i, end) for i in range(start, end, bm))
        start = end
    plan = torch.tensor(descriptors, dtype=torch.int32).to(x.device)
    weights = (layer.w13_weight, layer.w2_weight)
    if mode == "w4a16" and not hasattr(layer, "_hybrid_packed"):
        layer._hybrid_packed = [quantize(w, materialize_reference=False)[:2] for w in weights]

    def project(a, index):
        w = weights[index]
        n, k = w.shape[-2:]
        if a.size(1) != k or n % bn or k % 64 or not w.is_contiguous():
            raise ValueError(f"Unsupported grouped projection layout {tuple(w.shape)}")
        out = a.new_empty((a.size(0), n))
        grid = (len(descriptors), n // bn)
        if mode == "w4a16":
            packed, scales = layer._hybrid_packed[index]
            grouped[grid](a, packed, scales, out, plan, n, k, bm, bn, num_warps=4)
        else:
            grouped_bf16[grid](a, w, out, plan, n, k, bm, bn, num_warps=4)
        return out

    gate, up = project(x[tokens], 0).chunk(2, dim=-1)
    y = project(F.silu(gate) * up, 1)
    by_slot = y.new_zeros((*topk.topk_ids.shape, y.size(-1)))
    by_slot[tokens, slots] = (y.float() * topk.topk_weights[tokens, slots, None].float()).to(y.dtype)
    result = by_slot.float().sum(dim=1)
    if config.routed_scaling_factor is not None:
        result.mul_(config.routed_scaling_factor)
    record(layer, mode, tokens.numel())
    return result.to(x.dtype)
