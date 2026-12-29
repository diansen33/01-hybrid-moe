"""Add model boundaries to the isolated Target Prefill rank probe."""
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
online = root / "_hybrid_moe_online.py"
patch(online, '{"000016", "000023", "000026"}', '{"000000"}')
anchor = "def e1_collective(op, group, call, tensor, *args):"
patch(online, anchor, '''def e1_model_boundary(layer, stage, tensor):
    if _e1_target_trace is not None:
        stamp = perf_counter_ns()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        _e1_target_trace.append(("model_boundary", f"{layer}:{stage}",
                                 tuple(tensor.shape), stamp, stamp, event, event))


''' + anchor)
boundary = root / "srt/models/_qwen35_boundary_probe.py"
anchor = "def enter(layer_id):\n    global layer, previous, current"
patch(boundary, anchor, anchor + "\n    layer = layer_id")
anchor = "def record(stage, tensor, **metadata):"
patch(boundary, anchor, anchor + '''
    if stage in ("attention_output", "moe_input", "routed_output",
                 "before_tp_reduce", "moe_output", "postprocess_main"):
        from sglang._hybrid_moe_online import e1_model_boundary

        if torch.is_tensor(tensor):
            e1_model_boundary(layer, stage, tensor)''')
