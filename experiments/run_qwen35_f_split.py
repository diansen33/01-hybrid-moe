"""Split the old P intervention into chunk control C and decode yield Y."""
from run_qwen35_e_joint import measure


def run_windows(root, out):
    for load, rate in (("mixed", .63), ("chat", .69)):
        measure(root, out, load, rate, "P", "warm")
        for stage, order in (("screen", "ACYP"), ("reverse", "PYCA")):
            for arm in order:
                result = measure(root, out, load, rate, arm, stage)
                if result[0] == "uncertain":
                    measure(root, out, load, rate, arm, stage+"clean")
