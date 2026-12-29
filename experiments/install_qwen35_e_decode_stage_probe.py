"""Split the native Draft phase on the isolated E1 rank overlay."""
import sys
from pathlib import Path

path = Path(sys.argv[1]) / "sglang/srt/speculative/eagle_worker_v2.py"
source = path.read_text()
for anchor, before, after in [
    ("        forward_batch, can_run_decode_cuda_graph = prepare_for_draft(",
     '        hybrid_online.mtp_trace(self, "draft_prepare", "begin")\n', ""),
    ("        n_inner = self.speculative_num_steps - 1",
     '        hybrid_online.mtp_trace(self, "draft_prepare", "end")\n', ""),
    ("                    self.draft_attn_backend.init_forward_metadata(forward_batch)",
     '                    hybrid_online.mtp_trace(self, "draft_metadata", "begin")\n',
     '\n                    hybrid_online.mtp_trace(self, "draft_metadata", "end")'),
    ("""                parent_list, top_scores_index, draft_tokens, draft_probs = (
                    self.draft_forward(forward_batch)
                )""",
     '                hybrid_online.mtp_trace(self, "draft_forward", "begin")\n',
     '\n                hybrid_online.mtp_trace(self, "draft_forward", "end")'),
]:
    if source.count(anchor) != 1:
        raise ValueError(f"Unexpected source at {path}: {anchor}")
    source = source.replace(anchor, before + anchor + after)
compile(source, str(path), "exec")
if path.is_symlink():
    path.unlink()
path.write_text(source)
