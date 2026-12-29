---
venue: IROS
year: 2022
repo: Alexei95__enpheeph
url: https://github.com/Alexei95/enpheeph
commit: e8627b9
paper: "enpheeph: A Fault Injection Framework for Spiking and Compressed Deep Neural Networks"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, docker/ (Dockerfile.demo, recompute_released.py, run_injections.py, run_overhead.py, compare_with_released.py, criterion.txt)
base_image: condaforge/miniforge3:24.3.0-0
gpu_required: optional
data: "weights and raw results bundled; CIFAR10 downloaded (170 MB); DVS128 Gesture not available to an automated download"
demo: recomputes the statements of the paper from the released csv files; with GPU and CIFAR10, re-runs parts of the fault sweep with the released weights
run_command: "docker build -f docker/Dockerfile.demo -t osrr/alexei95__enpheeph:demo . && docker run --rm osrr/alexei95__enpheeph:demo"
result: partial
result_detail: "Fault-free accuracy exact (84.83 / 92.52 %); ResNet18 at 5e-3: 58 of 60 layer tests within 1 point of the released csv, lowest 47.8 % (released 47.9 %); overhead at 1e5 faults -3 % against +135 % for PyTorchFI; the VGG11 drop to 45 % is one test at 6e-7 in the released csv and did not appear in 3 seeds; SNN not re-run"
fixes: "library taken from commit 9afdfa3 (HEAD does not fit the paper's scripts); packages resolved as of December 2021; injection type, data folder, seed and workers set in a wrapper; no upstream file changed"
image_size: 4.11 GB
build_minutes: 5
work_minutes: 153
date: "2026-12-29"
---

## Summary
The framework runs with the released weights, and dense fault injection costs no measurable time, as the paper says. Where I repeated
the authors' sweep, single layer tests agree with their csv files, often to the digit. Most statements about the curves also follow
from the released files, but some numbers in the text do not. The headline case (VGG11 from 84 % to 45 % at 7e-7) rests on one random
draw. The spiking network could not be re-run, so the result cannot be better than partial (fixed in the criterion beforehand).

## Repository
Library in `src/enpheeph`; the paper's scripts, weights, raw results and tool comparisons in `papers/iros2022`.

## Steps
1. HEAD needs Python 3.10, the paper's PyTorch 1.9.1 stops at 3.9, and HEAD no longer has two modules that `injector_script.py`
   imports (`utils.data_classes`, `injections.monitorabc`). The image installs the library of 9afdfa3, the commit that added the scripts.
2. PyTorch 1.9.1 + CUDA 10.2, CuPy 9.6, Lightning 1.5.2, Flash 0.5.2 as in the requirements; the rest resolved as of 2021-12-15.
3. The weights are pickles: their imported names were listed first, and they were loaded only in a container without network.
4. The criterion was written before any recomputation. An addendum, after level 1 and before the injection runs, added rates (6e-7, 4e-3)
   because the released csv differs from the text. The original checks were kept, although two were then expected to fail.
5. `run_injections.py` runs the authors' `main()` from a temporary copy with the chosen injection type. It walks the sweep in order and
   evaluates only the chosen rates. Tests with an empty mask get the fault-free result without a run.

## Result
**Level 1, released csv** (lowest accuracy over the layers per rate; tolerance 3 points, one sweep step)

| Statement of the paper | Released files | |
|---|---|---|
| ResNet18 outputs fall to 10 %, some rates near 5e-3 above | 10 %; 48 % at 5e-3 | yes |
| VGG11 outputs 84 -> 45 % at 7e-7, peaks back to 65 % | 46 % at **6e-7** (84.8 % at 7e-7); 66 % at 0.4 | yes, one step off |
| SNN outputs: first drop at 6e-2, at most 30 points | 5e-2; 27.7 points (fault-free only 58.3 %) | yes |
| SNN weights high until 7e-1 | first drop at 0.7 | yes |
| Quantised: ResNet18 first drop 9e-7; SNN constant until 7e-3 | 9e-7; 7e-3 | yes |
| Quantised VGG11: 25 % around 3e-5 | 24 % at 1e-5, 75 % at 3e-5 | no |
| Quantised VGG11 above random from 8e-3 to 8e-2 | peaks (81 % at 1e-2), but 8-10 % at four of these rates | partly |
| Sparse: range about 20 points, larger for VGG11 | VGG11 29, ResNet18 22 points | trend only |
| enpheeph overhead < 20 % | dense faults on ResNet18/VGG11: -9 to +1 % (SNN quantised +29 %); sparse: +38 % and +201 %, SNN sparse +227 % | dense only |
| PyTorchFI 200 % at 100 000 faults | 96 % (723 % at 1 000 000) | no |

The csv overheads are means against only 2-3 fault-free tests per file, so they are rough.

**Level 2, own runs** (full CIFAR10 test set, Quadro P3000, all layers)

| Run | Lowest here | Released | Layer tests within 1 point |
|---|---|---|---|
| fault-free VGG11 / ResNet18 | 84.83 / 92.52 % | same | - |
| ResNet18 outputs 5e-3 | 47.84 % | 47.92 % | 58/60 |
| ResNet18 outputs 4e-3 | 8.94 % | 10.34 % | 52/60 |
| VGG11 quantised 3e-5 | 75.00 % | 75.00 % | 22/22 |
| VGG11 outputs 7e-7, seeds 42 / 1 / 2 | 84.83 / 84.36 / 84.44 % | 84.83 % | 22, 22, 22 of 22 |
| VGG11 outputs 6e-7, seeds 42 / 1 / 2 | 80.97 / 83.81 / 84.83 % | 45.54 % | 20, 20, 21 of 22 |

- At 6e-7 only 6 to 8 of the 22 layers get any fault, mostly one per image. The released 45.5 % comes from one layer
  (`backbone.5`). With seed 42 the same layer had bit 30 selected here, but its mask was empty. The mask positions of the authors
  could not be reproduced (a search over small offsets of the random stream found no match), so this drop is neither confirmed nor refuted.
- Overhead on AlexNet, batch 10000, 30 repetitions, median, data loading included: enpheeph -0.5 / -3.0 / -2.6 % at 1e4 / 1e5 / 1e6
  faults (that is, none measurable); PyTorchFI 0.6.0 +14 / +135 / +1398 %. Load average about 1 to 1.4.

**Criterion:** P1 (fault-free) and P5 (overhead) hold. P2 (45 % at 7e-7), P3 (ResNet18 <= 15 % at 5e-3) and P4 (quantised VGG11 25 % at
3e-5) fail. In all three the own run gives the value of the released csv: the checks came from the text of the paper. Result: partial.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/Alexei95__enpheeph.git
cd Alexei95__enpheeph
docker build -f docker/Dockerfile.demo -t osrr/alexei95__enpheeph:demo .
docker run --rm osrr/alexei95__enpheeph:demo                        # level 1, no GPU or data
mkdir -p <data>/CIFAR10 <out>                                       # <out> must be writable by uid 1001
curl -L https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz | tar xz -C <data>/CIFAR10
R="docker run --rm --network none --gpus all --shm-size=2g -v <data>:/data -v <out>:/out osrr/alexei95__enpheeph:demo python /opt/repo/docker"
$R/run_injections.py --model resnet18 --rates 5e-3 --out /out/res_5e-3.csv         # about 20 min here
$R/run_injections.py --model vgg11 --rates 6e-7 7e-7 --out /out/vgg_s42.csv        # --seed 1, --seed 2
$R/run_injections.py --model vgg11 --type quantized_activation --rates 3e-5 --out /out/vggq_s42.csv
$R/compare_with_released.py /out/res_5e-3.csv
$R/run_overhead.py 30 /out/overhead.csv
```

## Limitations / notes
- This is a sample: 2 of 63 rates per network for outputs, 1 for quantised VGG11. Weight faults, sparse faults, quantised ResNet18, the
  segmentation network and CPU injection were not re-run.
- SNN: figshare, the source tried for DVS128 Gesture, refused the automated download (HTTP 403), so only the released csv was used.
- Sparse mode in the released script: the number of faults is `|U(0,1) - rate| * n`, not `rate * n`, and the location is the sparse
  *values*, while the paper says indices. The released sparse csv already changes accuracy at rate 0, which fits this. If those files
  come from this version of the script, the horizontal axis of Fig. 9 is not the fault rate.
- TensorFI2 was not run. In the overhead test two bits (30, 31) are flipped, so that the next ReLU cannot hide the fault.
- Review (main session): the lowest accuracies and the agreement counts of all own runs, the released values quoted at 4e-3, 5e-3, 6e-7, 7e-7, 0.4, 1e-5 and 3e-5, and the six overhead figures were recomputed from the csv files with separate code and match. Without the data loading time, enpheeph stays at -7 to -8 % and PyTorchFI at 1e5 faults is at +1250 %, so the PyTorchFI figure depends strongly on what is timed. The sparse-mode formula was confirmed in `injector_script.py:194-196`. The SNN statements were not recomputed.
