# CLAUDE.md

## What it is
enpheeph (IROS 2022, arXiv 2208.00328): fault injection for PyTorch networks. Faults are bit flips in layer outputs, weights,
quantised or sparse outputs, applied through forward hooks with NumPy (CPU) or CuPy (GPU) bit masks.

## Layout
- `src/enpheeph/`: `handlers/` (which injections are active), `injections/` (fault and monitor classes, `plugins/` for masks,
  indexing and storage), `integrations/pytorchlightning/` (callback that sets the hooks in `Trainer.test`).
- `papers/iros2022/experiments/`: `injector_script.py` (the random sweep), `results/configs`, `results/weights` (released networks),
  `results/injection_results` (released csv). `papers/iros2022/comparisons/`: PyTorchFI, TensorFI2.
- `tests/`: pytest.

## Pitfalls
- HEAD needs Python >= 3.10, while the paper's requirements (PyTorch 1.9.1) stop at 3.9, and HEAD moved `utils.data_classes` and
  `injections.monitorabc`, which the paper's scripts import. The image therefore installs the library of commit 9afdfa3.
- `injector_script.py` has the injection type written in the code (`sparse_activation` active) and a fixed data folder.
- In its sparse mode the number of faults is `|U(0,1) - rate| * n`, not `rate * n`, and it targets the values, not the indices.

## Docker (replication files)
    docker build -f docker/Dockerfile.demo -t osrr/alexei95__enpheeph:demo .
    docker run --rm osrr/alexei95__enpheeph:demo        # recompute the statements from the released csv
With CIFAR10 unpacked in `<data>/CIFAR10/cifar-10-batches-py` and an output folder writable by uid 1001:
    docker run --rm --gpus all --shm-size=2g -v <data>:/data -v <out>:/out osrr/alexei95__enpheeph:demo \
        python /opt/repo/docker/run_injections.py --model vgg11 --rates 6e-7 7e-7 --out /out/vgg_s42.csv
    ... python /opt/repo/docker/run_overhead.py 30 /out/overhead.csv
    ... python /opt/repo/docker/compare_with_released.py /out/vgg_s42.csv
`docker/criterion.txt` is the pass criterion, written before the runs.
