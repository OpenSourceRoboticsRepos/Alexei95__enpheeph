"""Recompute the statements of the paper from the raw results released by the authors."""
import csv
import datetime
import os
import pathlib
import re
import statistics
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[1] / "papers" / "iros2022"
RES = REPO / "experiments" / "results" / "injection_results"
SUFFIX = "one_random_bit_random_uniform_distribution"
RUNS = {
    "resnet18_output": ("resnet18_image_classification_gpu_activation_", "resnet18_image_classification_random_gpu.csv"),
    "vgg11_output": ("vgg11_image_classification_gpu_activation_", "vgg11_image_classification_random_gpu.csv"),
    "resnet18_weight": ("resnet18_image_classification_gpu_weight_", "resnet18_image_classification_random_gpu.csv"),
    "vgg11_weight": ("vgg11_image_classification_gpu_weight_", "vgg11_image_classification_random_gpu.csv"),
    "snn_output": ("snn_dvsgesture_gpu_activation_", "snn_dvsgesture.csv"),
    "snn_weight": ("snn_dvsgesture_gpu_weight_", "snn_dvsgesture.csv"),
    "resnet18_quantised": ("resnet18_image_classification_gpu_quantized_activation_", "resnet18.csv"),
    "vgg11_quantised": ("vgg11_image_classification_gpu_quantized_activation_", "vgg11.csv"),
    "snn_quantised": ("snn_dvsgesture_gpu_quantized_activation_", "snn_dvsgesture.csv"),
    "resnet18_sparse": ("resnet18_image_classification_gpu_sparse_activation_", "resnet18_image_classification_random_gpu_complete.csv"),
    "vgg11_sparse": ("vgg11_image_classification_gpu_sparse_activation_", "vgg11_image_classification_random_gpu_complete.csv"),
    "snn_sparse": ("snn_dvsgesture_gpu_sparse_activation_", "snn_dvsgesture.csv"),
}


def load(name):
    """Return rows (rate, layer, seconds, accuracy) in file order."""
    folder, filename = RUNS[name]
    rows, column = [], 3
    with open(RES / (folder + SUFFIX) / filename, newline="") as handle:
        for line in csv.reader(handle):
            if not line:
                continue
            if line[0] == "randomness":
                column = next((i for i, c in enumerate(line) if "accuracy" in c or "acc" in c), 3)
                continue
            if line[0] == "custom":
                continue
            rows.append((float(line[0]), line[1], float(line[2]), float(line[column])))
    return rows


def seconds(text):
    """Parse the h:mm:ss.ffffff list of one line of the PyTorchFI logs."""
    out = []
    for h, m, s in re.findall(r"(\d+):(\d+):(\d+\.\d+)", text):
        out.append(datetime.timedelta(hours=int(h), minutes=int(m), seconds=float(s)).total_seconds())
    return out


def main():
    out_dir = pathlib.Path(os.environ.get("OUT_DIR") or tempfile.mkdtemp())
    n_curves = 0
    with open(out_dir / "released_lowest_accuracy.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "rate", "lowest_accuracy", "highest_accuracy", "layer_of_lowest", "layers"])
        for name in RUNS:
            rows = load(name)
            base = [r for r in rows if r[1] == "-"][0][3]
            curve = {}
            for r in rows:
                if r[1] != "-":
                    curve.setdefault(r[0], []).append(r)
            low = {rate: min(v, key=lambda r: r[3]) for rate, v in sorted(curve.items())}
            for rate, worst in low.items():
                writer.writerow([name, rate, worst[3], max(r[3] for r in curve[rate]), worst[1], len(curve[rate])])
            positive = {k: v[3] for k, v in low.items() if k > 0}
            drop = next((k for k, v in positive.items() if v < base - 0.05), None)
            print(f"\n{name}: fault-free {100 * base:.2f} %, rates {len(positive)}, layer tests {sum(map(len, curve.values()))}")
            print(f"  lowest {100 * min(positive.values()):.2f} %; first drop > 5 points at rate {drop}")
            print("  rate:lowest " + " ".join(f"{k:.0e}:{100 * v:.0f}" for k, v in positive.items()))
            ref = {}
            for r in rows:
                if r[0] == 0 and r[1] != "-":
                    ref.setdefault(r[1], []).append(r[2])
            golden = [r[2] for r in rows if r[1] == "-"]
            inj = [r[2] for r in rows if r[0] > 0]
            zero = [t for v in ref.values() for t in v]
            print(f"  seconds per test, median: no injection {statistics.median(golden):.2f} (n={len(golden)}), "
                  f"rate 0 with hook {statistics.median(zero):.2f} (n={len(zero)}), rate > 0 {statistics.median(inj):.2f} (n={len(inj)}); "
                  f"mean ratio to no injection {statistics.mean(inj) / statistics.mean(golden):.2f}")
            n_curves += len(positive) >= 60

    print("\nPyTorchFI logs of the authors (AlexNet, batch 10000, median seconds)")
    for path in sorted((REPO / "comparisons/pytorchfi/pytorchfi_results").glob("*.txt")):
        text = path.read_text()
        groups = [seconds(line) for line in text.splitlines() if line.count(":") > 20]
        labelled = [seconds("\n".join(re.findall(rf"{w} Time Execution: (\S+)", text))) for w in ("Golden", "Corrupt")]
        groups = groups[-2:] if len(groups) >= 2 else labelled
        if len(groups) == 2 and all(groups):
            g, c = map(statistics.median, groups)
            print(f"  {path.name}: golden {g:.3f} corrupt {c:.3f} overhead {100 * (c / g - 1):.0f} %")
        else:
            print(f"  {path.name}: not parsed")
    print(f"\n[demo] RESULT: {'PASS' if n_curves == len(RUNS) else 'INCOMPLETE'} ({n_curves}/{len(RUNS)} released sweeps recomputed)")


if __name__ == "__main__":
    main()
