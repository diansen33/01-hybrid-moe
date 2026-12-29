"""Summarise one P1A real capture file before the chunk probe consumes it."""

import argparse
import json
from pathlib import Path

import torch


def stats(tensor):
    value = dict(shape=list(tensor.shape), stride=list(tensor.stride()),
                 dtype=str(tensor.dtype))
    if tensor.is_floating_point():
        data = tensor.float()
        value.update(abs_max=float(data.abs().max()), abs_mean=float(data.abs().mean()),
                     nonzero=int((data != 0).sum()), elements=data.numel())
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    data = torch.load(args.capture, map_location="cpu", weights_only=True)
    report = {key: stats(value) for key, value in data.items() if isinstance(value, torch.Tensor)}
    report.update({key: value for key, value in data.items() if not isinstance(value, torch.Tensor)})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
