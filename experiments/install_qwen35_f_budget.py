"""Selective Decode yield, one decision per TP group in the synchronous E overlay."""
from pathlib import Path
import sys
from install_qwen35_e_joint import install


def should_yield(gap, age, remaining):
    # A-fit Mixed P90 Prefill 550ms, Decode 432ms rounded up, 100ms
    # host/transport reserve. Streaming deadline and first output deadline are separate.
    decode = 0.45
    prefill = 0.55
    reserve = 0.10
    blocks = max(1, (remaining + 2047) // 2048)
    risk = gap + prefill + decode + reserve >= 3
    first_ok = age + blocks * prefill + decode + reserve <= 3
    return risk and first_ok


def build(base, target):
    install(base.resolve(), target)
    path = target / "sglang/srt/managers/scheduler.py"
    src = path.read_text()
    for anchor, replacement in [
        ('        """A normal scheduler loop."""', '''        """A normal scheduler loop."""
        self.f_last_decode = None'''),
        ("                hybrid_online.cohort_reattach(self, batch)", """                hybrid_online.cohort_reattach(self, batch)
                if batch.forward_mode.is_decode():
                    self.f_last_decode = time.perf_counter()"""),
        ('        if yield_decode:\n            new_batch = None', '''        if not active:
            self.f_last_decode = None
        if (arm == "B" and len(active) >= 8 and self.f_last_decode is not None
                and last_batch is not None and last_batch.forward_mode.is_extend()
                and not running_batch.is_prefill_only
                and (self.chunked_req is not None or
                     (self.waiting_queue and self.get_num_allocatable_reqs(len(active)) > 0
                      and not running_batch.batch_is_full))):
            vote = torch.zeros(1, dtype=torch.int32, device="cpu")
            if self.ps.tp_rank == 0:
                head = self.chunked_req if self.chunked_req is not None else self.waiting_queue[0]
                now = time.perf_counter()
                gap = now - self.f_last_decode
                age = now - head.time_stats.wait_queue_entry_time
                remaining = len(head.origin_input_ids)
                if self.chunked_req is not None:
                    remaining -= head.extend_range.end
                vote[0] = int(f_should_yield(gap, age, remaining))
                print("F_BUDGET", active[0].cache_salt, head.rid, gap, age, remaining, vote.item(), flush=True)
            torch.distributed.broadcast(vote, src=self.tp_group.first_rank, group=self.tp_cpu_group)
            yield_decode = bool(vote.item())
        if yield_decode:
            new_batch = None''')]:
        if src.count(anchor) != 1:
            raise ValueError(anchor)
        src = src.replace(anchor, replacement)
    import inspect
    src += "\n" + inspect.getsource(should_yield).replace("def should_yield", "def f_should_yield")
    compile(src, str(path), "exec")
    path.write_text(src)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
