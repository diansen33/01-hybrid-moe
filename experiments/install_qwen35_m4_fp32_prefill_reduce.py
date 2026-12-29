"""Install FP32 attention TP and MoE reductions for Qwen prefill."""
import argparse
from pathlib import Path

from install_sglang_online_experts import replace_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('overlay', type=Path)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = args.overlay / 'sglang/srt'
    model = root / 'models/qwen3_5.py'
    comm = root / 'layers/communicator.py'
    moe = root / 'models/qwen2_moe.py'
    original = model.read_text(encoding='utf-8')
    start = original.index('class Qwen3_5LinearDecoderLayer')
    end = original.index('class Qwen3_5AttentionDecoderLayer')
    anchor = '        # Fully Connected\n'
    marks = ('        self.layer_communicator.post_attention_layernorm._m4_fp32_prefill = True\n'
             '        self.mlp._m4_fp32_prefill = True\n' + anchor)
    legacy = '        if self.linear_attn.layer_id == 0:\n' + ''.join(
        '    ' + line for line in marks.splitlines(keepends=True)[:-1]) + anchor
    linear = original[start:end]
    edited = replace_once(linear, legacy if legacy in linear else anchor, marks)
    finish = original.index('class Qwen3_5ForCausalLM', end)
    attention = replace_once(original[end:finish], anchor, marks)
    patches = {model: original[:start] + edited + attention + original[finish:]}
    source = comm.read_text(encoding='utf-8')
    anchor = '    @staticmethod\n    def _tp_attn_all_reduce_and_layernorm('
    helper = (
        '    @staticmethod\n'
        '    def _m4_prefill_reduce(tensor, layernorm, batch, reduce):\n'
        '        mode = batch.forward_mode\n'
        '        if (getattr(layernorm, "_m4_fp32_prefill", False)\n'
        '                and mode.is_extend() and not mode.is_target_verify()\n'
        '                and tensor.dtype == torch.bfloat16):\n'
        '            return reduce(tensor.float()).to(tensor.dtype)\n'
        '        return reduce(tensor)\n\n' + anchor)
    source = replace_once(source, anchor, helper)
    for function, old, new in (
        ('_tp_attn_all_reduce_and_layernorm',
         '        hidden_states = get_parallel().attn_tp_group.all_reduce(hidden_states)\n',
         '        hidden_states = CommunicateWithAllReduceAndLayerNormFn._m4_prefill_reduce(\n'
         '            hidden_states, layernorm, forward_batch, get_parallel().attn_tp_group.all_reduce\n'
         '        )\n'),
        ('_gather_hidden_states_and_residual',
         '                else:\n                    hidden_states = attention_tensor_model_parallel_all_reduce(\n'
         '                        hidden_states\n                    )\n',
         '                else:\n                    hidden_states = CommunicateWithAllReduceAndLayerNormFn._m4_prefill_reduce(\n'
         '                        hidden_states, layernorm, forward_batch, attention_tensor_model_parallel_all_reduce\n'
         '                    )\n'),
    ):
        start = source.index(f'    def {function}(')
        end = source.index('\n    @staticmethod', start)
        source = source[:start] + replace_once(source[start:end], old, new) + source[end:]
    patches[comm] = source
    source = moe.read_text(encoding='utf-8')
    anchor = '        self.layer_id = layer_id\n'
    start = source.index('class Qwen2MoeSparseMoeBlock')
    end = source.index('class Qwen2MoeAttention', start)
    block = source[start:end]
    old_identity = anchor + '        if layer_id == 0:\n            self.m4_prefill_moe_partial = nn.Identity()\n'
    block = replace_once(block, old_identity if old_identity in block else anchor,
                         anchor + '        self.m4_prefill_moe_partial = nn.Identity()\n')
    reduce = (
        '            final_hidden_states = hybrid_online.timed_mtp_phase(\n'
        '                "ep", hybrid_online.hierarchical_combine, self,\n'
        '                final_hidden_states, tensor_model_parallel_all_reduce,\n'
        '            )\n'
    )
    candidate = (
        '            if (getattr(self, "_m4_fp32_prefill", False) and forward_batch is not None\n'
        '                    and forward_batch.forward_mode.is_extend()\n'
        '                    and not forward_batch.forward_mode.is_target_verify()\n'
        '                    and final_hidden_states.dtype == torch.bfloat16):\n'
        '                partial = self.m4_prefill_moe_partial(final_hidden_states)\n'
        '                final_hidden_states = hybrid_online.timed_mtp_phase(\n'
        '                    "ep", hybrid_online.hierarchical_combine, self,\n'
        '                    partial.float(), tensor_model_parallel_all_reduce,\n'
        '                ).to(partial.dtype)\n'
        '            else:\n' + ''.join('    ' + line for line in reduce.splitlines(keepends=True)))
    block = replace_once(block, reduce, candidate)
    patches[moe] = source[:start] + block + source[end:]
    for path, content in patches.items():
        compile(content, str(path), 'exec')
    for path, content in patches.items():
        if content == path.read_text(encoding='utf-8'):
            print('UNCHANGED', path)
            continue
        print('APPLY', path)
        if args.apply:
            with path.with_suffix('.py.pre-m4-all-fp32').open('x', encoding='utf-8') as backup:
                backup.write(path.read_text(encoding='utf-8'))
            path.write_text(content, encoding='utf-8')


if __name__ == '__main__':
    main()
