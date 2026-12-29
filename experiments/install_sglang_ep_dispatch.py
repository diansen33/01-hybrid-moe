"""Route CoreX BF16 EP through the existing Triton MoE implementations."""

import argparse
import ast
import os
from pathlib import Path
import shutil
import tempfile


METHOD = """    def forward_oot(
        self, layer: torch.nn.Module, dispatch_output: StandardDispatchOutput
    ) -> CombineInput:
        # Keep the dispatcher/runner/combine contract of the Triton BF16 path.
        if (
            os.environ.get("HYBRID_MOE_SGLANG_EP_TRITON") == "1"
            and layer.moe_ep_size > 1
            and self.runner.runner_backend.is_triton()
        ):
            return self.forward_cuda(layer, dispatch_output)
        return self.forward_native(layer, dispatch_output)

"""


def update_dispatch(source):
    tree = ast.parse(source)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "UnquantizedFusedMoEMethod")
    methods = {node.name for node in cls.body if isinstance(node, ast.FunctionDef)}
    if "forward_oot" in methods:
        if METHOD in source:
            return source
        raise ValueError("UnquantizedFusedMoEMethod already has a different OOT implementation")
    if "forward_cuda" not in methods:
        raise ValueError("Expected the upstream Triton-capable forward_cuda")
    if not any(isinstance(node, ast.Assign) and ast.unparse(node) == "forward_native = forward_cpu"
               for node in cls.body):
        raise ValueError("Unexpected unquantized native forwarding implementation")
    lines = source.splitlines(keepends=True)
    lines.insert(cls.end_lineno, "\n" + METHOD)
    patched = "".join(lines)
    if "\nimport os\n" not in patched:
        patched = patched.replace("\nimport logging\n", "\nimport logging\nimport os\n", 1)
    if "\nimport os\n" not in patched:
        raise ValueError("Cannot locate the module import block")
    compile(patched, "unquant.py", "exec")
    return patched


def update_activation(source):
    anchor = """        elif _is_cuda or _is_hip or _is_xpu:
            if filter_expert and _is_cuda:
"""
    branch = """        elif filter_expert and os.environ.get("HYBRID_MOE_SGLANG_EP_TRITON") == "1":
            act_and_mul_triton(
                intermediate_cache1.view(-1, N),
                intermediate_cache2,
                config,
                topk_ids,
                expert_ids,
                down_moe_use_tma,
                activation,
            )
"""
    if branch + anchor in source:
        return source
    if source.count(anchor) != 1:
        raise ValueError("Cannot locate the gated activation in the Triton MoE runner")
    patched = source.replace(anchor, branch + anchor, 1)
    if "\nimport os\n" not in patched:
        patched = patched.replace("\nimport logging\n", "\nimport logging\nimport os\n", 1)
    if "\nimport os\n" not in patched:
        raise ValueError("Cannot locate the MoE activation module import block")
    compile(patched, "fused_moe.py", "exec")
    return patched


def install(path, original, patched):
    if patched == original:
        print(f"Already installed in {path}")
        return
    backup = path.with_suffix(".py.pre-hybrid-moe-ep")
    if backup.exists() and backup.read_text(encoding="utf-8") != original:
        raise ValueError(f"Backup differs from the source being changed: {backup}")
    if not backup.exists():
        shutil.copy2(path, backup)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".unquant-", delete=False) as staged:
        staged.write(patched)
    temporary = Path(staged.name)
    try:
        shutil.copymode(path, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Installed scoped OOT dispatch in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overlay", type=Path)
    args = parser.parse_args()
    layers = args.overlay / "sglang/srt/layers"
    files = (
        (layers / "quantization/unquant.py", update_dispatch),
        (layers / "moe/moe_runner/triton_utils/fused_moe.py", update_activation),
    )
    edits = []
    for path, update in files:
        original = path.read_text(encoding="utf-8")
        edits.append((path, original, update(original)))
    for edit in edits:
        install(*edit)


if __name__ == "__main__":
    main()
