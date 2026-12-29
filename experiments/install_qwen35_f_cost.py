"""Collect synchronized-scheduler host boundaries; phase marks are launch times."""
from pathlib import Path
import sys
from install_qwen35_e_joint import install

base, target = map(Path, sys.argv[1:])
install(base.resolve(), target)
srt = target / "sglang/srt"
path = srt / "managers/scheduler.py"
src = path.read_text()
anchor = """                result = self.run_batch(batch)
                self.process_batch_result(batch, result)
                hybrid_online.cohort_reattach(self, batch)"""
assert src.count(anchor) == 1
src = src.replace(anchor, """                trace = self.ps.tp_rank == 0
                if trace:
                    import json
                    reqs = list(batch.reqs)
                    decode = batch.forward_mode.is_decode()
                    lengths = [len(r.output_ids) for r in reqs]
                    checks = sum(r.spec_verify_ct for r in reqs)
                    row = dict(window=reqs[0].cache_salt, phase="decode" if decode else "prefill",
                               b=len(reqs), ctx=sum(r.seqlen for r in reqs) if decode else sum(batch.prefix_lens),
                               new=0 if decode else batch.extend_num_tokens, wait=len(self.waiting_queue),
                               hist=sum(r.spec_num_correct_drafts for r in reqs)/max(checks, 1),
                               checks=checks, rids=[r.rid for r in reqs], before=lengths,
                               previous_k=self.model_worker.speculative_num_steps)
                    self.model_worker.f_marks = {}
                    row["ts"] = time.monotonic_ns()
                result = self.run_batch(batch)
                self.process_batch_result(batch, result)
                if trace:
                    row.update(end=time.monotonic_ns(), k=self.model_worker.speculative_num_steps if decode else 0,
                               commits=[len(r.output_ids_through_stop)-n for r,n in zip(reqs,lengths)],
                               finished=[r.finished() for r in reqs], marks=self.model_worker.f_marks)
                    print("F_ROW " + json.dumps(row, separators=(",", ":")), flush=True)
                hybrid_online.cohort_reattach(self, batch)""")
compile(src, str(path), "exec")
path.write_text(src)
path = srt / "speculative/eagle_worker_v2.py"
src = path.read_text()
import re
src, count = re.subn(r'(?m)^( +)hybrid_online.mtp_trace\(self, "(\w+)", "(\w+)"\)$',
    r'\g<0>\n\1if hasattr(self, "f_marks"):\n\1    self.f_marks["\2_\3"] = time.monotonic_ns()', src)
assert count == 8
compile(src, str(path), "exec")
path.write_text(src)
