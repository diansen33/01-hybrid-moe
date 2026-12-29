"""Install the isolated eager-only Packed Verify experiment into the CoreX overlay."""

import argparse
from pathlib import Path


def replace(source, before, after):
    if after in source:
        return source
    if source.count(before) != 1:
        raise ValueError(f"Missing or ambiguous overlay anchor {before!r}")
    return source.replace(before, after)


def worker(source):
    source = replace(source, '    hybrid_online.mtp_trace(target_worker, "verify_target", "begin")',
                     '''    from qwen35_m4_packed_verify import check_commit, pack_forward, finish_forward

    packed = pack_forward(target_worker, batch, verify_input, verify_forward_batch, can_run_cuda_graph, topk)
    if packed and hybrid_online.m4_numerics is not None:
        raise ValueError("Packed Verify needs its own state probe")
    hybrid_online.mtp_trace(target_worker, "verify_target", "begin")''')
    source = replace(source, '    logits_output = forward_batch_output.logits_output\n',
                   '''    if packed:
        finish_forward(packed, verify_input, forward_batch_output)
    logits_output = forward_batch_output.logits_output
''')
    return replace(source, '    hybrid_online.mtp_trace(target_worker, "verify_commit", "end")',
                   '''    if packed:
        check_commit(target_worker, batch, verify_input, packed, logits_output, accept_lens, accept_index)
    hybrid_online.mtp_trace(target_worker, "verify_commit", "end")''')


def attention(source):
    return replace(source, '''            mask_indptr = self.mask_indptr
            mask_indptr[1 : bs + 1] = torch.cumsum(seq_mask_len[:bs], dim=0)
            mask_indptr = mask_indptr[: bs + 1]
            max_extend_len = num_draft_tokens
''', '''            if getattr(forward_batch, "m4_packed_layout", None) is not None:
                from qwen35_m4_packed_verify import attention_metadata

                qo_indptr, custom_mask, widths = attention_metadata(
                    self, forward_batch, num_draft_tokens)
                seq_mask_len = widths * (forward_batch.seq_lens + widths)
            mask_indptr = self.mask_indptr
            mask_indptr[1 : bs + 1] = torch.cumsum(seq_mask_len[:bs], dim=0)
            mask_indptr = mask_indptr[: bs + 1]
            max_extend_len = num_draft_tokens
''')


def forward_batch(source):
    return replace(source, '    num_token_non_padded_cpu: int = None\n',
                   '''    num_token_non_padded_cpu: int = None
    m4_packed_layout: Optional[object] = None
    m4_packed_indices: Optional[torch.Tensor] = None
''')


def hybrid_metadata(source):
    return replace(source, '''                        forward_batch.input_ids.shape[0] + 1,
                        step=forward_batch.spec_info.draft_token_num,
''', '''                        (bs * forward_batch.spec_info.draft_token_num + 1)
                        if forward_batch.m4_packed_layout is not None
                        else forward_batch.input_ids.shape[0] + 1,
                        step=forward_batch.spec_info.draft_token_num,
''')


def gdn(source):
    native = '''        assert isinstance(mixed_qkv, torch.Tensor)
        seq_len = mixed_qkv.shape[0]
'''
    previous = '''        assert isinstance(mixed_qkv, torch.Tensor)
        packed_indices = getattr(forward_batch, "m4_packed_indices", None)
        if packed_indices is not None:
            from qwen35_m4_packed_verify import uniform_rows

            width = forward_batch.spec_info.draft_token_num * forward_batch.batch_size
            mixed_qkv = uniform_rows(mixed_qkv, packed_indices, width)
            a = uniform_rows(a, packed_indices, width)
            b = uniform_rows(b, packed_indices, width)
        seq_len = mixed_qkv.shape[0]
'''
    source = replace(source, previous if previous in source else native, '''        assert isinstance(mixed_qkv, torch.Tensor)
        packed_indices = getattr(forward_batch, "m4_packed_indices", None)
        if packed_indices is not None:
            from qwen35_m4_packed_verify import expand_gdn_rows

            mixed_qkv, a, b = expand_gdn_rows(
                mixed_qkv, a, b, forward_batch.m4_packed_layout,
                forward_batch.spec_info.draft_token_num,
            )
        seq_len = mixed_qkv.shape[0]
''')
    return replace(source, '''        return core_attn_out

    def _replayssm_fold_target_verify(''', '''        if packed_indices is not None:
            core_attn_out = core_attn_out.index_select(1, packed_indices)
        return core_attn_out

    def _replayssm_fold_target_verify(''')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overlay", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root = args.overlay / "sglang/srt"
    edits = {}
    for filename, transform in (
            ("speculative/eagle_worker_common.py", worker),
            ("model_executor/forward_batch_info.py", forward_batch),
            ("layers/attention/triton_backend.py", attention),
            ("layers/attention/hybrid_linear_attn_backend.py", hybrid_metadata),
            ("layers/attention/linear/gdn_backend.py", gdn)):
        path = root / filename
        old = path.read_text(encoding="utf-8")
        new = transform(old)
        compile(new, str(path), "exec")
        if new != old:
            edits[path] = (old, new)
    for path, (old, new) in edits.items():
        print(path)
        if args.apply:
            path.with_suffix(".py.pre-m4-packed").write_text(old, encoding="utf-8")
            staged = path.with_suffix(".py.m4-packed")
            staged.write_text(new, encoding="utf-8")
            staged.replace(path)


if __name__ == "__main__":
    main()
