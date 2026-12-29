"""Short CoreX probe for the installed Triton GDN Extend kernel."""

import argparse
import inspect
import json
from pathlib import Path

import torch

from sglang.kernels.ops.attention.fla.chunk import CHUNK_SIZE, chunk_gated_delta_rule
from summarize_qwen35_m4_prefill_trace import delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capture", type=Path, help="Captured q/k/v/g/beta and initial_state tensors")
    args = parser.parse_args()
    n = 3 * CHUNK_SIZE
    torch.manual_seed(42)
    if args.capture:
        inputs = torch.load(args.capture, map_location="cuda", weights_only=True)
        assert inputs["q"].shape[1] >= n
    else:
        inputs = {name: torch.randn((1, n, heads, 128), device="cuda").bfloat16()
                  for name, heads in (("q", 1), ("k", 1), ("v", 2))}
        inputs.update(g=-torch.rand((1, n, 2), device="cuda"),
                      beta=torch.rand((1, n, 2), device="cuda"),
                      initial_state=torch.zeros((1, 2, 128, 128), device="cuda"))
    index = torch.zeros(1, dtype=torch.int32, device="cuda")

    def run(cuts):
        state = inputs["initial_state"].clone()
        checkpoint, outputs = {}, []
        start = 0
        for size in cuts:
            end = start + size
            tensors = {name: inputs[name][:, start:end].contiguous()
                       for name in ("q", "k", "v", "g", "beta")}
            output, _, _ = chunk_gated_delta_rule(
                **tensors, initial_state=state, initial_state_indices=index,
                cu_seqlens=torch.tensor([0, size], dtype=torch.int64, device="cuda"),
                head_first=False, use_qk_l2norm_in_kernel=True,
            )
            outputs.append(output.cpu())
            checkpoint[end] = state.cpu()
            start = end
        return torch.cat(outputs, dim=1), checkpoint

    configurations = ((n,), (CHUNK_SIZE,) * 3, (CHUNK_SIZE + 9, CHUNK_SIZE - 9, CHUNK_SIZE))
    data = {str(cuts): [run(cuts), run(cuts)] for cuts in configurations}
    args.output.mkdir()
    torch.save(data, args.output / "states.pt")
    ref, ref_states = data[str((n,))][0]
    real = inputs.get("output")
    real = real.cpu() if real is not None else None
    results = {}
    for name, ((output, states), (again, again_states)) in data.items():
        first = next((i for i in range(n) if delta(ref[:, i], output[:, i]) is not None), None)
        results[name] = dict(first_output_diff=first, output_diff=delta(ref, output),
                             final_state_diff=delta(ref_states[n], states[n]),
                             repeat_output_diff=delta(output, again),
                             repeat_state_diffs={i: delta(v, again_states[i]) for i, v in states.items()})
    aligned = data[str(configurations[1])][0][1]
    unaligned = data[str(configurations[2])][0][1]
    common_state_diffs = {i: delta(aligned[i], unaligned[i]) for i in sorted(aligned.keys() & unaligned.keys())}
    report = dict(source=inspect.getfile(inspect.unwrap(chunk_gated_delta_rule)), chunk_size=CHUNK_SIZE,
                  capture=str(args.capture) if args.capture else None,
                  real_output_diff=delta(real, ref) if real is not None else None,
                  aligned_vs_unaligned_state_diffs=common_state_diffs,
                  inputs={key: dict(shape=list(value.shape), stride=list(value.stride()), dtype=str(value.dtype))
                          for key, value in inputs.items() if isinstance(value, torch.Tensor)}, results=results)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
