"""Install the request-tagged probe over the known FlagOS overlay."""

from pathlib import Path
import shutil
import sys


IMPORT = "\nfrom sglang.srt.models import _qwen35_boundary_probe as boundary\n"


def insert(source, anchor, code, count=1, after=False):
    if source.count(anchor) != count:
        raise ValueError(f"Unexpected anchor count for {anchor!r}")
    return source.replace(anchor, anchor + code if after else code + anchor)


def model(source):
    source = insert(source, "        # Pass through decoder layers\n", "        boundary.start()\n")
    source = insert(source, "            layer = self.layers[layer_idx]\n",
                    "            boundary.enter(layer_idx)\n", after=True)
    source = insert(source, "            hidden_states = self.linear_attn(\n",
                    '            boundary.record("linear_attention_input", hidden_states)\n')
    source = insert(source, "        # Fully Connected\n",
                    '        boundary.record("attention_output", hidden_states)\n', count=2)
    source = insert(source, "        with get_forward().scoped(\n",
                    '        boundary.record("moe_input", hidden_states)\n', count=2)
    source = insert(source, "        if fuse_mlp_allreduce:\n",
                    '        boundary.record("residual_main", hidden_states)\n'
                    '        boundary.record("residual_skip", residual)\n', count=2)
    return insert(source, "        return hidden_states, residual\n",
                  '        boundary.record("postprocess_main", hidden_states)\n'
                  '        boundary.record("postprocess_residual", residual)\n', count=2)


def shared(source):
    before, anchor, source = source.partition("    def forward_normal_dual_stream(")
    if not anchor:
        raise ValueError("Expected Qwen2 MoE dual-stream method")
    source = insert(source, "        if shared_output is not None:\n",
                    '        boundary.record("routed_output", final_hidden_states)\n'
                    '        boundary.record("shared_output", shared_output)\n')
    source = insert(source, "            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)\n",
                    '            boundary.record("before_tp_reduce", final_hidden_states)\n')
    return before + anchor + insert(source, "        # Debug removed - was causing issues during CUDA graph capture\n",
                  '        boundary.record("moe_output", final_hidden_states)\n')


def kernels(source):
    source = insert(source, "    if hooks and hooks.after_down:\n",
                    '    if boundary.active() and _use_intermediate and not use_fused_moe_sum_all_reduce and not down_moe_use_tma:\n'
                    '        boundary.down(intermediate_cache3, intermediate_cache2, w2, topk_ids, topk_weights,\n'
                    '                      not apply_router_weight_on_input and not no_combine)\n')
    return insert(source, "    del intermediate_cache3\n",
                  '    boundary.record("local_combine", out_hidden_states, fused_collective=use_fused_moe_sum_all_reduce,\n'
                  '                    down_tma=down_moe_use_tma)\n')


def main():
    root = Path(sys.argv[1]) / "sglang/srt"
    edits = []
    for relative, update in (
        ("models/qwen3_5.py", model),
        ("models/qwen2_moe.py", shared),
        ("layers/moe/moe_runner/triton_utils/fused_moe.py", kernels),
    ):
        path = root / relative
        backup = path.with_suffix(".py.pre-boundary-probe")
        original = backup.read_text() if backup.exists() else path.read_text()
        old_probe_backup = path.with_suffix(".py.pre-nan-probe")
        source = old_probe_backup.read_text() if update is kernels and "NANPROBE" in original else original
        patched = update(insert(source, "import torch\n", IMPORT, after=True))
        compile(patched, str(path), "exec")
        edits.append((path, backup, patched))
    helper = Path(__file__).with_name("qwen35_boundary_probe.py")
    shutil.copyfile(helper, root / "models/_qwen35_boundary_probe.py")
    for path, backup, patched in edits:
        if not backup.exists():
            shutil.copy2(path, backup)
        staged = path.with_suffix(".py.boundary-tmp")
        staged.write_text(patched)
        staged.chmod(path.stat().st_mode & 0o777)
        staged.replace(path)


if __name__ == "__main__":
    main()
