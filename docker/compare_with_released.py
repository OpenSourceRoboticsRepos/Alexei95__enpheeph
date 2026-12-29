"""Compare the csv files of run_injections.py with the released result of the same layer and rate.

Rows beyond the released number of tests are ignored: the authors' main() ends with one more
fault-free test. A layer that is used twice (the ReLU of ResNet18) has two tests per rate: they are paired in order.
"""
import collections
import csv
import math
import sys

from recompute_released import load

KINDS = {"activation": "output", "quantized_activation": "quantised", "weight": "weight", "sparse_activation": "sparse"}


def main():
    for path in sys.argv[1:]:
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        released = load(f"{rows[0]['model']}_{KINDS[rows[0]['type']]}")
        print(f"\n{path}: fault-free {100 * float(rows[0]['accuracy']):.2f} %, released {100 * released[0][3]:.2f} %")
        for rate in sorted({float(r["rate"]) for r in rows if r["layer"] != "-"}):
            theirs = collections.defaultdict(list)
            for r in released:
                if r[1] != "-" and math.isclose(r[0], rate, rel_tol=1e-6):
                    theirs[r[1]].append(r[3])
            mine = [r for r in rows if r["layer"] != "-" and float(r["rate"]) == rate]
            pairs = [(r, float(r["accuracy"]), theirs[r["layer"]].pop(0)) for r in mine if theirs[r["layer"]]]
            faulty = [p for p in pairs if p[0]["seconds"]]
            hit = [p for p in pairs if min(p[1], p[2]) < released[0][3] - 0.01]
            close = sum(abs(a - b) <= 0.01 for _, a, b in pairs)
            close_faulty = sum(abs(a - b) <= 0.01 for _, a, b in faulty)
            low = min(pairs, key=lambda p: p[1])
            print(f"rate {rate:.0e}: {len(pairs)} layer tests, {len(faulty)} with faults; lowest {100 * low[1]:.2f} % in {low[0]['layer']}, "
                  f"released lowest {100 * min(p[2] for p in pairs):.2f} %; within 1 point {close}/{len(pairs)} (with faults {close_faulty}/{len(faulty)})")
            for r, a, b in hit:
                print(f"    {r['layer']:36s} bit {r['bit']:>2s} faults {r['faults_per_image']:>6s}  here {100 * a:6.2f}  released {100 * b:6.2f}")


if __name__ == "__main__":
    main()
