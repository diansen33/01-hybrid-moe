"""Add phase timing for slow batches to an existing isolated E1 overlay."""
import sys
from pathlib import Path


def replace(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"Unexpected source at {path}")
    source = source.replace(old, new)
    compile(source, str(path), "exec")
    if path.is_symlink():
        path.unlink()
    path.write_text(source)


overlay = Path(sys.argv[1]) / "sglang"
replace(
    overlay / "_hybrid_moe_online.py",
    """def mtp_trace(worker, stage, event):
    if _pair and torch.distributed.get_rank() == 0:
        if event == "begin" and stage in ("draft", "draft_prefill"):
            _host_stages.clear()
        _host_stages[f"{stage}_{event}"] = perf_counter_ns()""",
    """def mtp_trace(worker, stage, event):
    _host_stages[f"{stage}_{event}"] = perf_counter_ns()""",
)
replace(
    overlay / "srt/managers/scheduler.py",
    """                run_start = time.monotonic_ns()
                result = self.run_batch(batch)
                run_end = time.monotonic_ns()""",
    """                hybrid_online._host_stages.clear()
                run_start = time.monotonic_ns()
                result = self.run_batch(batch)
                run_end = time.monotonic_ns()
                if run_end - run_start >= 1_000_000_000:
                    logger.info("E1_PHASES %s %s %s %s %s",
                                self.ps.tp_rank, run_start, run_end, batch.forward_mode,
                                hybrid_online._host_stages)""",
)
