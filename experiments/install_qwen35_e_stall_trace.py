"""Install E1 probes in a batch-local symlink copy of the SGLang overlay."""
from pathlib import Path
import subprocess
import sys


def patch(root, name, anchor, replacement):
    path = root / name
    source = path.read_text()
    if source.count(anchor) != 1:
        raise ValueError(f"Unexpected source at {path}")
    source = source.replace(anchor, replacement)
    compile(source, str(path), "exec")
    path.unlink()
    path.write_text(source)


source, dest = (Path(arg).resolve() for arg in sys.argv[1:])
subprocess.run(["cp", "-as", str(source), str(dest)], check=True)
anchor = """            # Get the next batch to run
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            self.cur_batch_for_debug = batch

            # Launch the current batch
            if batch:
                result = self.run_batch(batch)
                self.process_batch_result(batch, result)
                hybrid_online.cohort_reattach(self, batch)
"""
replacement = anchor.replace(
    "            plan =",
    "            selected_from = time.monotonic_ns()\n            plan =",
).replace(
    "                result = self.run_batch(batch)",
    """                rids = [req.rid for req in batch.reqs] if self.ps.tp_rank == 0 else []
                run_start = time.monotonic_ns()
                result = self.run_batch(batch)
                run_end = time.monotonic_ns()""",
).replace(
    "                hybrid_online.cohort_reattach",
    """                if rids:
                    logger.info("E1_BATCH %s %s %s %s %s %s %s",
                                selected_from, run_start, run_end, time.monotonic_ns(),
                                batch.forward_mode, len(self.waiting_queue), rids)
                hybrid_online.cohort_reattach""",
)
patch(dest, "sglang/srt/managers/scheduler.py", anchor, replacement)

anchor = """            async for content in self.tokenizer_manager.generate_request(
                adapted_request, raw_request
            ):
                index = content.get("index", 0)

                prompt_tokens[index] = self._reported_prompt_tokens(
"""
patch(
    dest,
    "sglang/srt/entrypoints/openai/serving_chat.py",
    anchor,
    anchor.replace('                index =', """                if isinstance(request.rid, str) and request.rid.startswith("moehy-e-"):
                    logger.info("E1_TOKENIZER_OUTPUT %s %s %s", time.monotonic_ns(),
                                request.rid, content["meta_info"].get("completion_tokens"))
                index ="""),
)
