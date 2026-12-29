"""Use implemented CoreX ops for the EP route buffers in the FlagOS overlay."""

import argparse
from pathlib import Path
import shutil


ALIGN = """    if (
        not ignore_invalid_expert
        and os.environ.get("HYBRID_MOE_SGLANG_EP_BUFFER_OPS") == "1"
    ):
        from flag_gems.fused.moe_align_block_size import moe_align_block_size as align

        # FlagGems counts nonnegative buckets. Reserve bucket zero for the
        # filtered routes, then restore the -1 block sentinel for the GEMMs.
        sorted_ids, blocks, count = align(topk_ids + 1, block_size, num_experts + 1)
        return sorted_ids, blocks - 1, count

"""
REDUCE_ANCHOR = """            if _use_moe_sum_reduce_torch_compile(num_tokens):"""
REDUCE = """            if os.environ.get("HYBRID_MOE_SGLANG_EP_BUFFER_OPS") == "1":
                moe_sum_reduce_triton(intermediate_cache3, out_hidden_states, routed_scaling_factor)
            elif _use_moe_sum_reduce_torch_compile(num_tokens):"""


def replace_once(source, anchor, code):
    if code in source:
        return source
    if anchor not in source:
        raise ValueError(f"Missing expected source anchor: {anchor!r}")
    return source.replace(anchor, code, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overlay", type=Path)
    args = parser.parse_args()
    root = args.overlay / "sglang/srt/layers/moe/moe_runner/triton_utils"
    align_anchor = "    if topk_ids.numel() < num_experts + 1:"
    changes = (
        ("moe_align_block_size.py", align_anchor, ALIGN + align_anchor),
        ("fused_moe.py", REDUCE_ANCHOR, REDUCE),
    )
    edits = []
    for filename, anchor, code in changes:
        path = root / filename
        original = path.read_text(encoding="utf-8")
        updated = replace_once(original, anchor, code)
        if filename == "moe_align_block_size.py" and "\nimport os\n" not in updated:
            updated = replace_once(updated, "from typing import Tuple", "import os\nfrom typing import Tuple")
        compile(updated, str(path), "exec")
        if original != updated:
            edits.append((path, updated))
    for path, updated in edits:
        backup = path.with_suffix(".py.pre-ep-buffer-ops")
        if not backup.exists():
            shutil.copy2(path, backup)
        staged = path.with_suffix(".py.ep-buffer-tmp")
        staged.write_text(updated, encoding="utf-8")
        staged.chmod(path.stat().st_mode & 0o777)
        staged.replace(path)


if __name__ == "__main__":
    main()
