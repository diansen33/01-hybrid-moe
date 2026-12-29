"""Patch an isolated overlay to trace Target collectives for three known requests."""
from pathlib import Path
import sys


def patch(path, anchor, replacement):
    source = path.read_text()
    if source.count(anchor) != 1:
        raise ValueError(f"Unexpected source at {path}")
    source = source.replace(anchor, replacement)
    compile(source, str(path), "exec")
    if path.is_symlink():
        path.unlink()
    path.write_text(source)


root = Path(sys.argv[1]) / "sglang"
worker = root / "srt/speculative/eagle_worker_v2.py"
anchor = """            batch_output = self.target_worker.forward_batch_generation(
                batch, capture_hidden_mode=target_capture_mode
            )"""
patch(worker, anchor, """            with hybrid_online.e1_target_collectives(batch):
                batch_output = self.target_worker.forward_batch_generation(
                    batch, capture_hidden_mode=target_capture_mode
                )""")

group = root / "srt/distributed/parallel_state.py"
for name in ("all_reduce", "all_gather"):
    if name == "all_reduce":
        anchor = "    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:"
        args = "input_"
    else:
        anchor = """    def all_gather(
        self,
        input_: torch.Tensor,
        dim: int = -1,
        output_tensor_list: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:"""
        args = "input_, dim, output_tensor_list"
    # Keep the stock implementation available to the trace wrapper.
    import_line = "        from sglang._hybrid_moe_online import e1_collective\n"
    patch(group, anchor, anchor + "\n" + import_line
          + f'        return e1_collective("{name}", self.unique_name, self._e1_{name}, {args})\n\n'
          + anchor.replace(f"def {name}(", f"def _e1_{name}("))

online = root / "_hybrid_moe_online.py"
anchor = "def mtp_trace(worker, stage, event):"
patch(online, anchor, '''from contextlib import contextmanager as e1_contextmanager

_e1_target_trace = None


@e1_contextmanager
def e1_target_collectives(batch):
    global _e1_target_trace
    rids = [req.rid for req in batch.reqs]
    if not any(rid.startswith("moehy-e-") and rid.rsplit("-", 1)[-1] in
               {"000016", "000023", "000026"} for rid in rids):
        yield
        return
    origin = torch.cuda.Event(enable_timing=True)
    origin.record()
    started = perf_counter_ns()
    trace = []
    _e1_target_trace = trace
    try:
        yield
        returned = perf_counter_ns()
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        end.synchronize()
        spans = [(op, group, shape, h0, h1,
                  origin.elapsed_time(g0), origin.elapsed_time(g1))
                 for op, group, shape, h0, h1, g0, g1 in trace]
        print("E1_TARGET", torch.distributed.get_rank(), started, returned,
              origin.elapsed_time(end), rids, spans, flush=True)
    finally:
        _e1_target_trace = None


def e1_collective(op, group, call, tensor, *args):
    if _e1_target_trace is None:
        return call(tensor, *args)
    g0 = torch.cuda.Event(enable_timing=True)
    g1 = torch.cuda.Event(enable_timing=True)
    g0.record()
    h0 = perf_counter_ns()
    result = call(tensor, *args)
    h1 = perf_counter_ns()
    g1.record()
    _e1_target_trace.append((op, group, tuple(tensor.shape), h0, h1, g0, g1))
    return result


''' + anchor)
