"""Paired EP, TP and overlap measurements on the 16-Device BI-V150 instance."""

from datetime import timedelta
from itertools import chain
import json
import os
from statistics import median

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=65))
    assert dist.get_world_size() == torch.cuda.device_count() == 16
    world = dist.group.WORLD
    numa = [list(range(8)), list(range(8, 16))]
    across_tp = [[i, i + 8] for i in range(8)]
    board_tp = [[i, i + 1] for i in range(0, 16, 2)]
    striped_ep = [list(range(0, 16, 2)), list(range(1, 16, 2))]
    groups = {}
    for members in chain(numa, across_tp, board_tp, striped_ep):
        handle = dist.new_group(members)
        if rank in members:
            groups[tuple(members)] = handle

    def select(partition):
        members = next(members for members in partition if rank in members)
        return groups[tuple(members)], members

    local_group, local_members = select(numa)
    pair_group, _ = select(across_tp)
    board_group, board_members = select(board_tp)
    stripe_group, stripe_members = select(striped_ep)
    cross_side = rank // 8
    aliases = {"board_tp": (stripe_group, stripe_members, board_group, board_members),
               "numa_ep": (local_group, local_members, pair_group, across_tp[rank % 8])}

    def emit(section, **data):
        if rank == 0:
            print(json.dumps(dict(section=section, **data), sort_keys=True), flush=True)

    def time_arms(arms, iterations=12, windows=5):
        names = list(arms)
        samples = {name: [] for name in names}
        for name in names:
            for _ in range(4):
                arms[name]()
        for window in range(windows):
            order = names if window % 2 == 0 else list(reversed(names))
            for name in order:
                dist.barrier(device_ids=[rank])
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(iterations):
                    arms[name]()
                end.record()
                end.synchronize()
                elapsed = start.elapsed_time(end) * 1000 / iterations
                worst = torch.tensor([elapsed], device=device, dtype=torch.float32)
                dist.all_reduce(worst, op=dist.ReduceOp.MAX)
                samples[name].append(worst.item())
        return {name: {"median_us": round(median(vals), 2),
                       "windows_us": [round(v, 2) for v in vals]}
                for name, vals in samples.items()}

    def markers(src, destinations, n):
        stride = 2**18
        columns = torch.arange(n, device=device, dtype=torch.int32)
        dest_ids = torch.tensor(destinations, device=device, dtype=torch.int32)
        return (src * 16 + dest_ids[:, None]) * stride + columns

    def flat_and_hierarchical(n, ep_group, members):
        width = len(members)
        per_numa = width // 2
        sources = members.index(rank)
        my_slice = slice(cross_side * per_numa, (cross_side + 1) * per_numa)
        peer_slice = slice((1 - cross_side) * per_numa, (2 - cross_side) * per_numa)
        if width == 16:
            inner_group, cross_group = local_group, pair_group
        else:
            inner_groups = [[i for i in members if i // 8 == node] for node in (0, 1)]
            inner_group = inner_handles[tuple(inner_groups[cross_side])]
            matching_ranks = [inner_groups[0][sources % per_numa],
                              inner_groups[1][sources % per_numa]]
            cross_group = groups[tuple(matching_ranks)]

        send = markers(rank, members, n)
        flat_out = torch.empty_like(send)
        hier_out = torch.empty_like(send)
        remote = torch.empty((per_numa, n), device=device, dtype=torch.int32)
        packed = torch.empty((per_numa, 2, n), device=device, dtype=torch.int32)
        received = torch.empty_like(packed)
        split = [0, per_numa] if cross_side == 0 else [per_numa, 0]

        def flat():
            dist.all_to_all_single(flat_out, send, group=ep_group)

        def hierarchical():
            dist.all_to_all_single(remote, send[peer_slice], split, split, group=cross_group)
            packed[:, cross_side, :].copy_(send[my_slice])
            packed[:, 1 - cross_side, :].copy_(remote)
            dist.all_to_all_single(received, packed, group=inner_group)
            hier_out[:per_numa].copy_(received[:, 0])
            hier_out[per_numa:].copy_(received[:, 1])

        flat()
        hierarchical()
        expected = torch.cat([markers(src, [rank], n) for src in members])
        assert torch.equal(flat_out, expected)
        assert torch.equal(hier_out, expected)
        return time_arms({"flat": flat, "hierarchical_paired": hierarchical})

    def tp_ep_sequence(n, ep_group, members, tp_group, tp_members):
        send = markers(rank, members, n)
        inbound = torch.empty_like(send)
        returned = torch.empty_like(send)
        tp_input = torch.full((n,), rank, device=device, dtype=torch.int32)

        def exchange():
            dist.all_to_all_single(inbound, send, group=ep_group)

        def reduce():
            dist.all_reduce(tp_input, group=tp_group)

        def sequence():
            exchange()
            reduce()
            dist.all_to_all_single(returned, inbound, group=ep_group)

        sequence()
        assert torch.equal(returned, send)
        assert (tp_input == sum(tp_members)).all().item()
        tp_input.zero_()
        return exchange, reduce, sequence

    def overlap(n, m):
        ep_exchange, _, _ = tp_ep_sequence(n, stripe_group, stripe_members, board_group, board_members)
        x = torch.full((4, m, 2048), 1 / 64, dtype=torch.bfloat16, device=device)
        weight = torch.full((4, 2048, 1024), 1 / 64, dtype=torch.bfloat16, device=device)
        y = torch.empty((4, m, 1024), dtype=torch.bfloat16, device=device)
        main_stream = torch.cuda.current_stream()
        compute_stream = torch.cuda.Stream()

        def compute():
            torch.bmm(x, weight, out=y)

        def serial():
            ep_exchange()
            compute()

        def concurrent():
            compute_stream.wait_stream(main_stream)
            with torch.cuda.stream(compute_stream):
                compute()
            ep_exchange()
            main_stream.wait_stream(compute_stream)

        serial()
        reference = y.clone()
        concurrent()
        assert torch.equal(y, reference)
        assert (y == .5).all().item()
        return time_arms({"ep_only": ep_exchange, "gemm_only": compute,
                          "serial": serial, "two_stream": concurrent})


    def deduplicated_routes(tokens, fanout):
        # In each EP8 stripe, a token goes to its local expert rank and F
        # distinct remote expert ranks. The paired rank expands it locally.
        local_stripe = [i for i in stripe_members if i // 8 == cross_side]
        stripe_size = len(local_stripe)
        local_slot = local_stripe.index(rank)
        stripe_inner = inner_handles[tuple(local_stripe)]
        stride = 1024
        x = (torch.arange(tokens * stride, device=device, dtype=torch.int32)
             .reshape(tokens, stride) + rank * 2**20)

        targets = {(local_slot + offset) % stripe_size for offset in range(fanout)}
        sources = {(local_slot - offset) % stripe_size for offset in range(fanout)}
        local_send = [tokens if slot in targets else 0 for slot in range(stripe_size)]
        local_recv = [tokens if slot in sources else 0 for slot in range(stripe_size)]
        remote_rank_span = (1 - cross_side) * stripe_size
        flat_send = [0] * len(stripe_members)
        flat_recv = [0] * len(stripe_members)
        self_idx = stripe_members.index(rank)
        flat_send[self_idx] = flat_recv[self_idx] = tokens
        for slot in range(stripe_size):
            flat_send[remote_rank_span + slot] = local_send[slot]
            flat_recv[remote_rank_span + slot] = local_recv[slot]
        pair_split = [0, tokens] if cross_side == 0 else [tokens, 0]

        full_shape = (tokens * (fanout + 1), stride)
        full_send, full_recv, full_back = [torch.empty(full_shape, device=device,
                                                       dtype=torch.int32) for _ in range(3)]
        flat_out = torch.empty_like(x)
        forwarded = torch.empty_like(x)
        back_once = torch.empty_like(x)
        local_mix = torch.empty_like(x)
        local_shape = (tokens * fanout, stride)
        local_send_buffer, local_recv_buffer, local_back = [
            torch.empty(local_shape, device=device, dtype=torch.int32) for _ in range(3)
        ]
        dedup_out = torch.empty_like(x)

        def raw():
            full_send.view(fanout + 1, tokens, stride).copy_(x.expand(fanout + 1, -1, -1))
            dist.all_to_all_single(full_recv, full_send, flat_recv, flat_send, group=stripe_group)
            full_recv.add_(rank + 1)
            dist.all_to_all_single(full_back, full_recv, flat_send, flat_recv, group=stripe_group)
            torch.sum(full_back.view(fanout + 1, tokens, stride), dim=0,
                      dtype=torch.int32, out=flat_out)

        def dedup():
            dist.all_to_all_single(forwarded, x, pair_split, pair_split, group=pair_group)
            local_send_buffer.view(fanout, tokens, stride).copy_(forwarded.expand(fanout, -1, -1))
            dist.all_to_all_single(local_recv_buffer, local_send_buffer,
                                   local_recv, local_send, group=stripe_inner)
            local_recv_buffer.add_(rank + 1)
            dist.all_to_all_single(local_back, local_recv_buffer,
                                   local_send, local_recv, group=stripe_inner)
            torch.sum(local_back.view(fanout, tokens, stride), dim=0,
                      dtype=torch.int32, out=local_mix)
            dist.all_to_all_single(back_once, local_mix, pair_split, pair_split, group=pair_group)
            torch.add(back_once, x, out=dedup_out)
            dedup_out.add_(rank + 1)

        raw()
        dedup()
        assert torch.equal(flat_out, dedup_out)
        per_rank = 2 * tokens * stride * 4
        return per_rank, time_arms({"expanded_flat": raw, "deduplicated_hierarchical": dedup})

    def quantization_reference(k, n, m):
        experts = 4
        packed = torch.randint(-(2**31), 2**31 - 1, (experts, k // 8, n),
                               device=device, dtype=torch.int32)
        scales = torch.full((experts, k // 64, 1, n), 1 / 32,
                            dtype=torch.bfloat16, device=device)
        shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=device).view(1, 1, 8, 1)
        x = torch.ones((experts, m, k), dtype=torch.bfloat16, device=device)
        y = torch.empty((experts, m, n), dtype=torch.bfloat16, device=device)

        def unpack():
            q = ((packed.unsqueeze(2) >> shifts) & 15) - 8
            return (q.reshape(experts, k // 64, 64, n).bfloat16() * scales).view(experts, k, n)

        resident = unpack()
        check_column = int(packed[0, 0, 0].item())
        for idx in range(8):
            expected = (((check_column >> (4 * idx)) & 15) - 8) / 32
            assert resident[0, idx, 0].item() == expected

        def dense():
            torch.bmm(x, resident, out=y)

        def materialized():
            torch.bmm(x, unpack(), out=y)

        dense()
        reference = y.clone()
        materialized()
        assert torch.equal(reference, y)
        resident_bytes = resident.nbytes
        packed_bytes = packed.nbytes + scales.nbytes
        return resident_bytes, packed_bytes, time_arms({"bf16_resident": dense,
                                                        "unpack_then_gemm": materialized},
                                                       iterations=8)

    try:
        inner_handles = {}
        for members in striped_ep:
            for node in (0, 1):
                inner = tuple(i for i in members if i // 8 == node)
                handle = dist.new_group(list(inner))
                if rank in inner:
                    inner_handles[inner] = handle
        emit("start", devices=dist.get_world_size(), nccl=torch.cuda.nccl.version())
        for n in (1024, 8192, 32768):
            result = flat_and_hierarchical(n, world, list(range(16)))
            emit("hierarchy", width=16, bytes_per_peer=n * 4, result=result)
            result = flat_and_hierarchical(n, stripe_group, stripe_members)
            emit("hierarchy", width=8, concurrent_groups=2, bytes_per_peer=n * 4, result=result)

        for n in (1024, 32768):
            arms = {}
            for name, grouping in aliases.items():
                ep_op, tp_op, total = tp_ep_sequence(n, *grouping)
                arms[name + "_ep"] = ep_op
                arms[name + "_tp"] = tp_op
                arms[name + "_chain"] = total
            emit("placement", bytes_per_peer=n * 4, result=time_arms(arms))

        for n, m in ((1024, 8), (1024, 64), (32768, 8), (32768, 64)):
            emit("overlap", bytes_per_peer=n * 4, m=m, result=overlap(n, m))
        for tokens, fanout in ((8, 1), (8, 4), (32, 1), (32, 2), (32, 4),
                               (128, 2), (128, 4)):
            bytes_per_token_batch, result = deduplicated_routes(tokens, fanout)
            emit("dedup", tokens=tokens, remote_fanout=fanout, result=result,
                 cross_bytes_flat=bytes_per_token_batch * fanout,
                 cross_bytes_dedup=bytes_per_token_batch)
        for projection, k, n in (("gate_up", 2048, 512), ("down", 256, 2048)):
            for m in (1, 32):
                bf16_bytes, packed_bytes, result = quantization_reference(k, n, m)
                emit("w4", projection=projection, m=m, bf16_bytes=bf16_bytes,
                     packed_bytes=packed_bytes, result=result)
        emit("complete")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

