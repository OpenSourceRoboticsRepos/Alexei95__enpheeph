"""Run a chosen part of the authors' random fault sweep with the released CIFAR10 weights.

main() of papers/iros2022/experiments/injector_script.py does the work. It has the injection
type written in the code, so a temporary copy with another type is imported. The sweep is
walked in the authors' order, but only the selected rates are evaluated: for the others the
random numbers of the test loop are drawn and thrown away, so that a selected test sees the
same random state as in the full sweep. Tests whose random mask is empty are not evaluated:
they get the fault-free result and an empty "seconds" column.
"""
import argparse
import csv
import datetime
import importlib.util
import math
import os
import pathlib
import random
import sys
import tempfile
import types

import flash
import torch

EXPERIMENTS = pathlib.Path(__file__).resolve().parents[1] / "papers" / "iros2022" / "experiments"
CONFIGS = EXPERIMENTS / "results" / "configs"
RATES = [0] + sum(([x * 10 ** y for x in range(1, 10)] for y in range(-7, 0)), []) + [1]


def load_script(kind, folder):
    text = (EXPERIMENTS / "injector_script.py").read_text()
    active = '    inj_type = "sparse_activation"\n'
    if text.count("\n" + active) != 1:
        raise RuntimeError("unexpected injector_script.py")
    path = pathlib.Path(folder) / "injector_script_copy.py"
    path.write_text(text.replace("\n" + active, f'\n    inj_type = "{kind}"\n'))
    spec = importlib.util.spec_from_file_location("injector_script_copy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def count_draws(before, after, limit=200000):
    """Number of 32-bit numbers taken from the torch CPU generator between two states."""
    gen = torch.Generator()
    gen.set_state(before)
    for n in range(limit):
        if torch.equal(gen.get_state(), after):
            return n
        torch.empty(1, dtype=torch.int32).random_(generator=gen)
    raise RuntimeError("random state of the test loop not matched")


def handler_active(trainer):
    callback = next(c for c in trainer.callbacks if hasattr(c, "injection_handler"))
    return bool(callback.injection_handler.active_injections)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["vgg11", "resnet18"], required=True)
    parser.add_argument("--type", default="activation", choices=["activation", "quantized_activation", "sparse_activation", "weight"])
    parser.add_argument("--rates", type=float, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-tests", type=int, default=0, help="stop after this many tests (smoke test)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    chosen = {r for r in RATES for s in args.rates if math.isclose(r, s, rel_tol=1e-6)}
    if len(chosen) != len(set(args.rates)):
        raise SystemExit("rate not in the sweep")
    sweep = RATES[: RATES.index(max(chosen)) + 1]

    work = tempfile.mkdtemp()
    script = load_script(args.type, work)
    script.DATASET_DIRECTORY = pathlib.Path(os.environ.get("DATA_DIR", "data"))

    sys.path.append(str(CONFIGS))
    import base_config
    import cifar10_config

    def patch(module, change):
        original = module.config

        def config(*a, **k):
            result = original(*a, **k)
            change(result)
            return result

        module.config = config

    patch(base_config, lambda c: c["seed_everything"].update(seed=args.seed))
    patch(cifar10_config, lambda c: c["datamodule"]["callable_args"].update(num_workers=args.workers))
    rate_module = types.ModuleType("random_multi_config")
    rate_module.config = lambda *a, **k: {"injection_config": {"randomness": sweep, "custom": False}}
    sys.modules["random_multi_config"] = rate_module

    state = {"rate": 0, "layer": "-", "bit": "", "faults": 0, "draws": None, "tests": 0}
    create = script.create_injections_for_layer_with_randomness_value

    def recording_create(config, layer, randomness):
        injections = create(config=config, layer=layer, randomness=randomness)
        state.update(rate=randomness, layer=script.compute_layer_module_name(layer), bit="", faults="")
        for inj in injections:
            state["bit"] = inj.location.bit_index[0]
            mask = inj.location.dimension_mask
            if mask and randomness in chosen:
                state["faults"] = int(sum(torch.tensor(m).sum().item() for m in mask.values()))
        return injections

    script.create_injections_for_layer_with_randomness_value = recording_create

    out = open(args.out, "w", newline="")
    writer = csv.writer(out)
    writer.writerow(["model", "type", "seed", "rate", "layer", "bit", "faults_per_image", "seconds", "accuracy", "cross_entropy"])
    test = flash.Trainer.test

    def selected_test(self, *a, **k):
        if state["draws"] is not None and state["rate"] not in chosen:
            torch.empty(state["draws"], dtype=torch.int32).random_()
            return [{"test_accuracy": float("nan"), "test_cross_entropy": float("nan")}]
        if state["faults"] == 0 and state["draws"] is not None and state["layer"] != "-" and not args.max_tests \
                and handler_active(self):
            # empty mask: the network is the fault-free one, so its result is copied
            torch.empty(state["draws"], dtype=torch.int32).random_()
            writer.writerow([args.model, args.type, args.seed, state["rate"], state["layer"], state["bit"], 0, "",
                             state["free"]["test_accuracy"], state["free"]["test_cross_entropy"]])
            return [dict(state["free"])]
        if not handler_active(self):  # fault-free test at the start or the end
            state.update(rate=0, layer="-", bit="", faults=0)
        before, py_before = torch.get_rng_state(), random.getstate()
        start = datetime.datetime.utcnow()
        result = test(self, *a, **k)
        spent = (datetime.datetime.utcnow() - start).total_seconds()
        if state["draws"] is None:
            state["free"] = dict(result[0])
            state["draws"] = count_draws(before, torch.get_rng_state())
            print(f"[demo] test loop draws {state['draws']} numbers; python generator untouched: {py_before == random.getstate()}")
        row = [args.model, args.type, args.seed, state["rate"], state["layer"], state["bit"], state["faults"], f"{spent:.3f}",
               result[0]["test_accuracy"], result[0]["test_cross_entropy"]]
        writer.writerow(row)
        out.flush()
        print("[demo]", *row)
        state["tests"] += 1
        if args.max_tests and state["tests"] >= args.max_tests:
            raise SystemExit(0)
        return result

    flash.Trainer.test = selected_test
    script.main([
        "--config", str(CONFIGS / "image_classification_config.py"),
        "--model-weight-file", str(EXPERIMENTS / "results" / "weights" / f"image_classification_{args.model}.pt"),
        "--storage-file", str(pathlib.Path(work) / "storage.sqlite"),
        "--csv-results", str(pathlib.Path(work) / "results.csv"),
        "--random", "--cpu" if args.cpu else "--gpu",
    ])
    out.close()
    print("[demo] RESULT: DONE")


if __name__ == "__main__":
    main()
