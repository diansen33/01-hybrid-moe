"""Install the one-prefill-batch policy in the isolated E experiment overlay."""
import sys
from pathlib import Path


path = Path(sys.argv[1]) / "sglang/srt/managers/scheduler.py"
source = path.read_text()
anchor = """        if self.dllm_config is not None:
            new_batch = self.get_new_batch_dllm(running_batch)
        else:
            prefill_plan = self.get_new_batch_prefill(running_batch)
"""
replacement = """        if self.dllm_config is not None:
            new_batch = self.get_new_batch_dllm(running_batch)
        elif (
            last_batch is not None
            and last_batch.forward_mode.is_extend()
            and not running_batch.is_empty()
            and not running_batch.is_prefill_only
        ):
            # Preserve queued/chunked prefill for the next scheduling iteration.
            new_batch = None
        else:
            prefill_plan = self.get_new_batch_prefill(running_batch)
"""
if source.count(anchor) != 1:
    raise ValueError(f"Unexpected selection code at {path}")
source = source.replace(anchor, replacement)
compile(source, str(path), "exec")
if path.is_symlink():
    path.unlink()
path.write_text(source)
