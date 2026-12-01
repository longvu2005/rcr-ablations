# RCR Simple Context ablation

Both variants run on Proposed commit `5d05c7dfe71c1574f65aa26cec1044ba6515a48c` plus the integration hooks pinned in `third_party/rcr`.

| ID | `--variant` | Context scorer |
| --- | --- | --- |
| B0 | `proposed` | Proposed's `RCRModel` and FineReasoner |
| B4 | `simple_context` | Per-Subject masked pooling and one MLP |

Both use the same CLIP text LoRA, native FAFA features, identity matching, target EvidenceBinding, target builder, objectives, mining, and scoring protocol. Their effective configs inherit the same Proposed YAML and differ in variant metadata and run paths. [Implementation details](docs/implementation.md)

## Setup

Use the same GPU dependency environment as Proposed. In a new environment, use Python 3.11 or 3.12.

```bash
git submodule update --init --recursive
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e 'third_party/rcr[proposed,dev]' -e '.[dev]'
```

For an existing checkout on GPU, use the update and publication steps below. The feature caches can be shared with Proposed when their recorded detector, scene, FAFA crop order and query text policy match. [GPU update and cache paths](docs/integration.md)

## Training

```bash
python -m rcr_ablations.run train --variant proposed --seed 0
python -m rcr_ablations.run train --variant simple_context --seed 0
```

The defaults are 25 epochs, 4 context warmup epochs, validation every 2 epochs, and Top-M 500. Validation runs in warmup and at the final epoch. Each evaluation uses the validation split and runs the Proposed calibration grid. The highest calibrated checkpoint score selects `best.pt` and the corresponding `selected.yaml`. W&B records training and validation metrics according to the config.

```text
runs/ablations/5d05c7d/<variant>/seed<seed>/
  config.yaml
  manifest.json
  last.pt
  best.pt
  selected.yaml
  evaluation/
```

The revision in the output path keeps runs from earlier bases available at their existing paths. Use `--set output.dir=...` for a custom directory. Inspect the config with `--print-config`.

Both variants share the derived supervision at `cache/5d05c7d/train-supervision.json`. Proposed builds it on the first run from the existing detections and train annotations.

## Resume and evaluation

```bash
python -m rcr_ablations.run train \
  --config runs/ablations/5d05c7d/simple_context/seed0/config.yaml --resume

python -m rcr_ablations.run train \
  --resume runs/ablations/5d05c7d/simple_context/seed0/last.pt

python -m rcr_ablations.run validate \
  --config runs/ablations/5d05c7d/simple_context/seed0/selected.yaml
```

Exact resume checks architecture, variant, source files, numerical configuration, inputs, caches and runtime. Checkpoints from the previous `fafa-partial-match-v2` architecture require a fresh run on this base. Their files and original Git revisions remain available for reproduction.

Keep the benchmark test split for the final evaluation after validation choices are frozen.

```bash
python -m rcr_ablations.run run \
  --config runs/ablations/5d05c7d/simple_context/seed0/selected.yaml --split test
```

The same commands accept the B0 path. `retrieve`, `evaluate` and offline `calibrate` use the original Proposed artifacts and selection contract. Relative dataset, frozen cache and FAFA paths resolve against the submodule. Output, checkpoint and derived supervision cache paths resolve against this repository.

## CPU verification

```bash
export PYTHONPATH="$PWD/src:$PWD/third_party/rcr/src:$PWD/third_party/rcr"
python -m pytest -q
cd third_party/rcr
python -m pytest -q
```

Tests compare B0 bitwise with the archived base and exercise both variants with synthetic features and checkpoints. [Verification results](docs/verification.md)
