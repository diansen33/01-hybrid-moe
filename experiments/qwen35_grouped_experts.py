import torch
import triton
import triton.language as tl

from qwen35_w4a16 import quantize


@triton.jit
def grouped(a, packed, scales, out, plan, N: tl.constexpr, K: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr):
    descriptor = plan + 3 * tl.program_id(0)
    expert = tl.load(descriptor)
    begin = tl.load(descriptor + 1)
    end = tl.load(descriptor + 2)
    rm = begin + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, 64)
    acc = tl.full((BM, BN), 0, tl.float32)
    row = expert * N + rn
    for tile in range(K // 64):
        k = tile * 64 + rk
        activation = tl.load(a + rm[:, None] * K + k[None, :], rm[:, None] < end, 0)
        byte = tl.load(packed + row[None, :] * (K // 2) + k[:, None] // 2)
        nibble = ((byte.to(tl.int32) >> (4 * (rk[:, None] % 2))) & 15) - 8
        scale = tl.load(scales + row * (K // 64) + tile)
        weight = (nibble.to(tl.float32) * scale[None, :].to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(activation, weight, acc)
    tl.store(out + rm[:, None] * N + rn[None, :], acc, rm[:, None] < end)


@triton.jit
def grouped_bf16(a, weight, out, plan, N: tl.constexpr, K: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr):
    descriptor = plan + 3 * tl.program_id(0)
    expert = tl.load(descriptor)
    begin = tl.load(descriptor + 1)
    end = tl.load(descriptor + 2)
    rm = begin + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, 64)
    acc = tl.full((BM, BN), 0, tl.float32)
    row = expert * N + rn
    for tile in range(K // 64):
        k = tile * 64 + rk
        activation = tl.load(a + rm[:, None] * K + k[None, :], rm[:, None] < end, 0)
        matrix = tl.load(weight + row[None, :] * K + k[:, None])
        acc = tl.dot(activation, matrix, acc)
    tl.store(out + rm[:, None] * N + rn[None, :], acc, rm[:, None] < end)


def capture():
    from transformers.distributed.expert_parallel import AllToAllEP

    instances = []
    original = AllToAllEP.__init__

    def init(implementation, experts, ep_mesh, tp_mesh):
        original(implementation, experts, ep_mesh, tp_mesh)
        instances.append((implementation, experts))

    AllToAllEP.__init__ = init
    return instances


def install(instances, expected_layers=40, *, residency="paired"):
    if len(instances) != expected_layers:
        raise ValueError(f"Expected {expected_layers} routed layers, got {len(instances)}")
    if residency not in ("paired", "bf16", "w4a16"):
        raise ValueError(f"Unknown expert residency: {residency}")
    initial_mode = {"paired": False, "bf16": "grouped_bf16", "w4a16": True}[residency]
    control = {"enabled": initial_mode, "calls": 0, "packed_bytes": 0, "bf16_bytes": 0,
               "resident_bf16_bytes": 0, "residency": residency}

    def bind(implementation, module):
        original = implementation.experts_forward if residency == "paired" else None
        projections = []
        for name in ("gate_up_proj", "down_proj"):
            tensor = getattr(module, name)
            local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
            n, k = local.shape[-2:]
            control["bf16_bytes"] += local.nbytes
            dense = local.detach() if residency != "w4a16" else None
            packed = scales = None
            if residency != "bf16":
                packed, scales, _ = quantize(local.detach(), materialize_reference=False)
                control["packed_bytes"] += packed.nbytes + scales.nbytes
            if dense is not None:
                control["resident_bf16_bytes"] += dense.nbytes
            else:
                setattr(module, name, None)
            projections.append((n, k, dense, packed, scales))

        def forward(hidden, ids, route_weights):
            if residency != "paired" and control["enabled"] != initial_mode:
                raise ValueError(f"Requested nonresident expert precision in {residency} mode")
            if not control["enabled"]:
                return original(hidden, ids, route_weights)
            control["calls"] += 1
            if hidden.size(0) == 0:
                return hidden
            expert_ids = ids[:, 0]
            order = torch.argsort(expert_ids)
            counts = torch.bincount(expert_ids, minlength=implementation.num_local_experts).tolist()
            bm, bn = 16, 32
            descriptors = []
            offset = 0
            for expert, count in enumerate(counts):
                for begin in range(offset, offset + count, bm):
                    descriptors.append((expert, begin, offset + count))
                offset += count
            plan = torch.tensor(descriptors, dtype=torch.int32).to(hidden.device)

            def project(activation, projection):
                n, k, dense, packed, scales = projection
                result = activation.new_empty((activation.size(0), n))
                grid = (len(descriptors), n // bn)
                if control["enabled"] == "grouped_bf16":
                    grouped_bf16[grid](activation, dense, result, plan, n, k, bm, bn, num_warps=4)
                else:
                    grouped[grid](activation, packed, scales, result, plan, n, k, bm, bn, num_warps=4)
                return result

            gate, up = project(hidden[order], projections[0]).chunk(2, dim=-1)
            intermediate = module.act_fn(gate) * up
            sorted_output = project(intermediate, projections[1])
            output = torch.empty_like(hidden)
            output[order] = sorted_output * route_weights[order]
            return output

        implementation.experts_forward = forward

    for implementation, module in instances:
        bind(implementation, module)
    return control
