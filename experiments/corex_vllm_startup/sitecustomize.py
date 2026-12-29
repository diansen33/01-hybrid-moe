"""Load existing Iluvatar compatibility hooks in each vLLM interpreter."""

import os
import sys


if os.environ.get("HYBRID_MOE_ILU_FA_STARTUP") == "1":
    from ixformer.contrib.vllm_flash_attn import flash_attn_varlen_func
    from vllm_iluvatar.ilu_patch.import_shims.vllm_flash_attn import SHIM_KEY, build_module

    if SHIM_KEY not in sys.modules:
        shim = build_module()
        if shim.flash_attn_varlen_func is not flash_attn_varlen_func:
            raise ImportError("Iluvatar FlashAttention shim did not bind the ixformer implementation")
        sys.modules[SHIM_KEY] = shim
        parent = sys.modules.get("vllm")
        if parent is not None:
            parent.vllm_flash_attn = shim

if os.environ.get("HYBRID_MOE_ILU_CUSTOM_OPS_STARTUP") == "1":
    from vllm import _custom_ops
    from vllm_iluvatar import _custom_ops as ilu_ops
    from vllm_iluvatar.ilu_patch.patch_custom_ops import _patch_custom_ops

    if _custom_ops.cutlass_scaled_mm_supports_fp8 is not ilu_ops.cutlass_scaled_mm_supports_fp8:
        _patch_custom_ops(_custom_ops)

if os.environ.get("HYBRID_MOE_ILU_NATIVE_OPS_STARTUP") == "1":
    from vllm_iluvatar.ilu_util.torch_ops_c import load_native_ops

    load_native_ops(strict=True)
