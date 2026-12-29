import json
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl
from safetensors import safe_open


@triton.jit
def gemm(a, packed, scales, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
         BM: tl.constexpr, BN: tl.constexpr):
    expert = tl.program_id(2)
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, 64)
    acc = tl.full((BM, BN), 0, tl.float32)
    for tile in range(K // 64):
        k = tile * 64 + rk
        activation = tl.load(a + (expert * M + rm[:, None]) * K + k[None, :], rm[:, None] < M, 0)
        row = expert * N + rn
        byte = tl.load(packed + row[None, :] * (K // 2) + k[:, None] // 2)
        nibble = ((byte.to(tl.int32) >> (4 * (rk[:, None] % 2))) & 15) - 8
        scale = tl.load(scales + row * (K // 64) + tile)
        weight = (nibble.to(tl.float32) * scale[None, :].to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(activation, weight, acc)
    tl.store(out + (expert * M + rm[:, None]) * N + rn[None, :], acc, rm[:, None] < M)


def quantize(weight, *, materialize_reference=True):
    blocks = weight.reshape(*weight.shape[:-1], -1, 64).float()
    scales = (blocks.abs().amax(dim=-1).clamp_min(1e-10) / 7).to(torch.bfloat16)
    codes = (blocks / scales.float().unsqueeze(-1)).round().clamp(-8, 7).to(torch.int32)
    reference = None
    if materialize_reference:
        reference = (codes.float() * scales.float().unsqueeze(-1)).reshape_as(weight).bfloat16()
    codes = codes.reshape_as(weight) + 8
    packed = (codes[..., ::2] | (codes[..., 1::2] << 4)).to(torch.uint8).contiguous()
    return packed, scales.contiguous(), reference


def timing(operation):
    samples = []
    for _ in range(5):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(30):
            operation()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000 / 30)
    return samples


def main():
    root = Path(__file__).resolve().parents[1] / "models/Qwen3.6-35B-A3B"
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    torch.manual_seed(13)
    for projection in ("gate_up_proj", "down_proj"):
        name = f"model.language_model.layers.0.mlp.experts.{projection}"
        with safe_open(root / index[name], framework="pt", device="cpu") as f:
            weight = f.get_slice(name)[:4].cuda().contiguous()
        packed, scales, reference = quantize(weight)
        experts, n, k = weight.shape
        for m in (1, 8, 32, 64):
            activation = torch.randn((experts, m, k), device="cuda", dtype=torch.bfloat16)
            output = torch.empty((experts, m, n), device="cuda", dtype=torch.bfloat16)
            baseline = torch.empty_like(output)

            def fused():
                gemm[(triton.cdiv(m, 16), triton.cdiv(n, 32), experts)](
                    activation, packed, scales, output, m, n, k, 16, 32, num_warps=4)

            def bf16():
                torch.bmm(activation, weight.transpose(1, 2), out=baseline)

            fused()
            bf16()
            expected = torch.bmm(activation, reference.transpose(1, 2))
            torch.testing.assert_close(output, expected, atol=0.015625, rtol=0.015625)
            pack_us = timing(fused)
            bf16_us = timing(bf16)
            relative_error = (output.float()-baseline.float()).norm() / baseline.float().norm()
            print("W4", json.dumps(dict(proj=projection, shape=[experts,m,n,k],
                  fused_us=median(pack_us), bf16_us=median(bf16_us), fused_samples=pack_us,
                  bf16_samples=bf16_us, max_abs_vs_quant=(output-expected).abs().max().item(),
                  relative_l2_vs_bf16=relative_error.item())), flush=True)


if __name__ == "__main__":
    main()
