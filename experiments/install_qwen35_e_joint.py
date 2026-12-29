"""Install the E scheduling policy in a separate view of the warmed service."""
from pathlib import Path
import sys


def install(source, target):
    # Only materialize the two patched modules. Preserve the original model overlay.
    files = {
        "sglang/srt/managers/scheduler.py",
        "sglang/srt/speculative/eagle_worker_v2.py",
    }
    parents = {parent for name in files for parent in Path(name).parents}
    for parent in sorted(parents, key=lambda x: len(x.parts)):
        (target / parent).mkdir()
        for entry in (source / parent).iterdir():
            rel = parent / entry.name
            if entry.name != "__pycache__" and rel not in parents and rel.as_posix() not in files:
                (target / rel).symlink_to(entry)

    def patch(name, edits):
        path = Path("sglang/srt") / name
        code = (source / path).read_text()
        for old, new in edits:
            if code.count(old) != 1:
                raise ValueError((path, old, code.count(old)))
            code = code.replace(old, new)
        compile(code, str(path), "exec")
        (target / path).write_text(code)

    patch("managers/scheduler.py", [
        ("        if self.dllm_config is not None:\n            new_batch = self.get_new_batch_dllm(running_batch)",
         """        active = running_batch.reqs
        arm = active[0].cache_salt.partition("-")[0] if active and active[0].cache_salt else None
        protect = arm in ("P", "J", "Y") and len(active) >= 8
        yield_decode = (protect and not running_batch.is_prefill_only
                        and last_batch is not None and last_batch.forward_mode.is_extend()
                        and (self.chunked_req is not None or self.waiting_queue))
        if yield_decode:
            new_batch = None
        elif self.dllm_config is not None:
            new_batch = self.get_new_batch_dllm(running_batch)"""),
        ("                running_batch, ret = hybrid_online.cohort_dispatch(self, running_batch)",
         """                running_batch, ret = hybrid_online.cohort_dispatch(self, running_batch)
                if ret is not None:
                    reqs = ret.reqs
                    checks = sum(r.spec_verify_ct for r in reqs)
                    accepted = sum(r.spec_num_correct_drafts for r in reqs)
                    # Use only committed history. Reduce verify rows at high load
                    # when the batch rarely benefits from a fourth draft.
                    short = (arm in ("S", "J") and len(reqs) >= 8 and
                             (yield_decode or (checks >= len(reqs) and 2 * accepted < 5 * checks)))
                    steps = 3 if short or arm == 'T' else 4
                    self.model_worker.adaptive_controller.params._route(len(reqs)).current_steps = steps
                    if self.ps.tp_rank == 0:
                        print("E_DECODE", reqs[0].cache_salt, len(reqs), steps, int(bool(yield_decode)), flush=True)"""),
        ("        chunked_prefill_size = self.chunked_prefill_size\n",
         """        chunked_prefill_size = self.chunked_prefill_size
        if running_bs >= 8:
            salt = running_batch.reqs[0].cache_salt
            if salt and salt.partition("-")[0] in ("P", "J", "C"):
                chunked_prefill_size = min(chunked_prefill_size, 512 if running_bs >= 12 else 1024)
                if self.ps.tp_rank == 0:
                    print("E_PREFILL", salt, running_bs, chunked_prefill_size, flush=True)
""")])
    # Scheduler selects the next tier. Do not also switch via the native EMA.
    patch("speculative/eagle_worker_v2.py", [
        ("""        elif self.adaptive_controller is not None:
            self.adaptive_controller.on_verify_complete(
                num_correct_drafts_per_req, batch_size=batch_size
            )""", ""),
        ("            self.activate_step_by_batch(batch.seq_lens.shape[0])",
         """            self.activate_step_by_batch(batch.seq_lens.shape[0])
            if self.speculative_num_steps != self.adaptive_controller.params.get_steps_for_batch(batch.seq_lens.shape[0]):
                raise RuntimeError("E adaptive state did not switch")""")])


if __name__ == "__main__":
    install(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
