"""Split the first MoE interval in the isolated single-Prefill overlay."""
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
patch(root / "_hybrid_moe_online.py", '{"000000"}', '{"000000", "000007"}')
boundary = root / "srt/models/_qwen35_boundary_probe.py"
patch(boundary, '("attention_output", "moe_input", "routed_output",',
      '("attention_output", "moe_input", "routed_output", '
      '"e1_shared_done", "e1_router_done", "e1_topk_done", "e1_experts_begin",')
moe = root / "srt/models/qwen2_moe.py"
anchor = """            final_hidden_states = self._forward_router_experts(hidden_states)

        boundary.record("routed_output", final_hidden_states)"""
patch(moe, anchor, '            boundary.record("e1_shared_done", hidden_states)\n' + anchor)
anchor = """        router_logits, _ = self.gate(hidden_states)
        topk_output = self.topk(hidden_states, router_logits)"""
patch(moe, anchor, """        router_logits, _ = self.gate(hidden_states)
        boundary.record("e1_router_done", hidden_states)
        topk_output = self.topk(hidden_states, router_logits)
        boundary.record("e1_topk_done", hidden_states)""")
anchor = '        return hybrid_online.timed_mtp_phase("expert", self.experts, hidden_states, topk_output)'
patch(moe, anchor, '        boundary.record("e1_experts_begin", hidden_states)\n' + anchor)
