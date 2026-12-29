"""Run-time overhead of enpheeph and PyTorchFI, set up like the authors' PyTorchFI script.

AlexNet for CIFAR10, one batch of 10000 copies of a test image, data loading included.
Faults are in the output of the first convolution (64 x 8 x 8), n per image.
"""
import csv
import os
import pathlib
import runpy
import statistics
import sys
import time

import enpheeph
import enpheeph.injections.plugins.mask.autopytorchmaskplugin
import torch
import torchvision
from pytorchfi.core import fault_injection

SCRIPT = (pathlib.Path(__file__).resolve().parents[1] / "papers/iros2022/comparisons/pytorchfi"
          / "pytorchfi_results/script.py")
BATCH = 10000


def enpheeph_fault(n):
    enums = enpheeph.utils.enums
    mask = (torch.arange(4096) < n).reshape(64, 8, 8)
    return enpheeph.injections.OutputPyTorchFault(
        location=enpheeph.utils.data_classes.FaultLocation(
            module_name="features.0",
            parameter_type=enums.ParameterType.Activation,
            dimension_index={enums.DimensionType.Batch: ..., enums.DimensionType.Time: ...},
            dimension_mask={enums.DimensionType.Tensor: mask.tolist()},
            bit_index=[30, 31],  # with the sign, so that the next ReLU cannot hide the fault
            bit_fault_value=enums.BitFaultValue.BitFlip,
        ),
        low_level_torch_plugin=enpheeph.injections.plugins.mask.autopytorchmaskplugin.AutoPyTorchMaskPlugin(),
        indexing_plugin=enpheeph.injections.plugins.indexing.IndexingPlugin(
            dimension_dict=enpheeph.utils.constants.PYTORCH_DIMENSION_DICT),
    )


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.environ.get("OUT_DIR", "."), "overhead.csv")
    torch.manual_seed(0)
    authors = runpy.run_path(str(SCRIPT), run_name="authors_script")
    norm = torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    data = torchvision.datasets.CIFAR10(
        os.path.join(os.environ.get("DATA_DIR", "data"), "CIFAR10"), train=False,
        transform=torchvision.transforms.Compose([torchvision.transforms.ToTensor(), norm]))
    loader = torch.utils.data.DataLoader(data, batch_size=BATCH, num_workers=1, sampler=authors["_get_custom_sampler"](0, BATCH))
    model = authors["alexnet"](num_classes=10).eval().cuda()
    pfi = fault_injection(model, BATCH, input_shape=[3, 32, 32], use_cuda=True)
    handler = enpheeph.handlers.InjectionHandler(
        injections=[], library_handler_plugin=enpheeph.handlers.plugins.PyTorchHandlerPlugin())

    def golden(_, images):
        return model(images)

    def with_enpheeph(n, images):
        handler.remove_injections()
        handler.add_injections([enpheeph_fault(n)])
        handler.activate()
        handler.setup(model)
        result = model(images)
        handler.teardown(model)
        return result

    def with_pytorchfi(n, images):
        total = n * BATCH
        cell = [i // BATCH for i in range(total)]
        faulty = pfi.declare_neuron_fi(
            batch=[i % BATCH for i in range(total)], layer_num=[0] * total, dim1=[c // 64 for c in cell],
            dim2=[c % 64 // 8 for c in cell], dim3=[c % 8 for c in cell], value=[10000.0] * total)
        return faulty.eval().cuda()(images)

    cases = [("golden", golden, 0)] + [(name, f, n) for n in (1, 10, 100)
                                       for name, f in (("enpheeph", with_enpheeph), ("pytorchfi", with_pytorchfi))]
    rows, reference = [], None
    with torch.no_grad():
        for rep in range(-1, reps):  # repetition -1 is a warm-up
            for name, function, n in cases:
                start = time.perf_counter()
                images = next(iter(loader))[0].cuda()
                torch.cuda.synchronize()
                loaded = time.perf_counter()
                result = function(n, images)
                torch.cuda.synchronize()
                end = time.perf_counter()
                if name == "golden":
                    reference = result
                changed = not torch.equal(result, reference)
                if changed == (name == "golden"):
                    raise RuntimeError(f"{name} {n}: output changed = {changed}")
                if rep >= 0:
                    rows.append((name, n * BATCH, rep, loaded - start, end - loaded, end - start))
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tool", "faults", "repetition", "load_s", "model_s", "total_s"])
        writer.writerows(rows)

    def median(name, n, column):
        return statistics.median(r[column] for r in rows if r[0] == name and r[1] == n * BATCH)

    for name, _, n in cases:
        total, alone = median(name, n, 5), median(name, n, 4)
        print(f"[demo] {name:9s} {n * BATCH:8d} faults: total {total:.3f} s ({100 * (total / median('golden', 0, 5) - 1):+.1f} %), "
              f"model only {alone:.4f} s ({100 * (alone / median('golden', 0, 4) - 1):+.1f} %)")
    print("[demo] RESULT: DONE")


if __name__ == "__main__":
    main()
