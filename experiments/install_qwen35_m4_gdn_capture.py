"""Capture real GDN extend inputs and output at gdn_backend.forward_extend for P1A."""

import argparse
from pathlib import Path

from install_sglang_online_experts import replace_once


IMPORT_ANCHOR = 'from typing import Optional, Tuple, Union\n\nimport torch\n'
IMPORT_MARKS = 'import os\nfrom pathlib import Path\n' + IMPORT_ANCHOR

HELPER_ANCHOR = '\nclass GDNKernelDispatcher:\n'
HELPER = '''
M4_GDN_CAPTURE_TOKENS = 192
M4_GDN_CAPTURE_LAYER = int(os.environ.get("M4_GDN_CAPTURE_LAYER", "0"))


def _m4_gdn_capture(layer, forward_batch, query, key, value, g, beta,
                    ssm_states_contig, state_cache_indices, query_start_loc):
    directory = os.environ.get("M4_GDN_CAPTURE")
    if not directory or layer.layer_id != M4_GDN_CAPTURE_LAYER:
        return None
    rank = torch.distributed.get_rank()
    if rank != 0:
        return None
    starts = forward_batch.extend_start_loc.tolist()
    lens = forward_batch.extend_seq_lens.tolist()
    pending = []
    for row, length in enumerate(lens):
        if length < M4_GDN_CAPTURE_TOKENS:
            continue
        start = starts[row]
        path = Path(directory) / (
            f"rank{rank:02d}-row{row:02d}-l{length:04d}"
            f"-s{int(forward_batch.seq_lens[row]):04d}.pt")
        if path.exists():
            continue
        tokens = M4_GDN_CAPTURE_TOKENS
        end = start + tokens

        def pick(tensor, begin=start, stop=end):
            return tensor[:, begin:stop].contiguous().clone().cpu()

        pending.append((path, dict(
            rank=rank, layer=int(layer.layer_id), row=row, tokens=tokens,
            seq_len=int(forward_batch.seq_lens[row]), extend_len=int(length),
            extend_start=int(start), cu_seqlens=query_start_loc.tolist(),
            positions=forward_batch.positions[start:end].tolist(),
            input_ids=forward_batch.input_ids[start:end].tolist(),
            initial_state=ssm_states_contig.index_select(
                0, state_cache_indices[row:row + 1]).clone().cpu(),
            q=pick(query), k=pick(key), v=pick(value),
            g=pick(g), beta=pick(beta),
        )))
    return pending or None


def _m4_gdn_capture_out(pending, core_attn_out):
    if not pending:
        return
    assert core_attn_out.ndim == 4, core_attn_out.shape
    for path, payload in pending:
        start = payload["extend_start"]
        payload["output"] = core_attn_out[
            :, start:start + payload["tokens"]
        ].contiguous().clone().cpu()
        with path.open("xb") as file:
            torch.save(payload, file)
        rank0_log(f"M4 GDN capture {path}")


class GDNKernelDispatcher:
'''

CALL_ANCHOR = (
    '            g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)\n'
    '            core_attn_out, last_recurrent_state, h = self.kernel_dispatcher.extend(\n'
)
CALL = (
    '            g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)\n'
    '            _m4_pending = _m4_gdn_capture(\n'
    '                layer, forward_batch, query, key, value, g, beta,\n'
    '                ssm_states_contig, state_cache_indices, query_start_loc)\n'
    '            core_attn_out, last_recurrent_state, h = self.kernel_dispatcher.extend(\n'
)

OUT_ANCHOR = (
    '                state_checkpoint_every_n_tokens=(\n'
    '                    forward_metadata.state_checkpoint_every_n_tokens\n'
    '                ),\n'
    '            )\n'
    '\n'
    '            if is_npu() and last_recurrent_state is not None:\n'
)
OUT = OUT_ANCHOR.replace(
    '            )\n\n            if is_npu()',
    '            )\n            _m4_gdn_capture_out(_m4_pending, core_attn_out)\n'
    '\n            if is_npu()',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overlay", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    path = args.overlay / "sglang/srt/layers/attention/linear/gdn_backend.py"
    original = path.read_text(encoding="utf-8")
    source = replace_once(original, IMPORT_ANCHOR, IMPORT_MARKS)
    source = replace_once(source, HELPER_ANCHOR, HELPER)
    source = replace_once(source, CALL_ANCHOR, CALL)
    source = replace_once(source, OUT_ANCHOR, OUT)
    compile(source, str(path), "exec")
    print("APPLY", path)
    if args.apply:
        backup = path.with_suffix(".py.pre-m4-gdn-capture")
        if not backup.exists():
            backup.write_text(original, encoding="utf-8")
        path.write_text(source, encoding="utf-8")


if __name__ == "__main__":
    main()
