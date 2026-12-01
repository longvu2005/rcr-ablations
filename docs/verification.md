# Verification on Proposed 5d05c7d

The base is `5d05c7dfe71c1574f65aa26cec1044ba6515a48c`. The hook commit is `f02facfb9246d13c7d89bda6f45125bce6651e29`. The previous ablation revision `cdec733` pins `3fefbda744c14c672c3f696162bf2584ced4e34c`.

| Check | Result |
| --- | --- |
| Ablation suite | 33 passed on Python 3.11.13 and PyTorch 2.2.2 CPU |
| Proposed suite | 381 passed on T9, six passed on an internal filesystem rerun, 55 skipped for unavailable CUDA |
| B0 versus untouched base archive | Bitwise equal train and eval initialization, RNG, query encodings, scores and gradients |
| B4 dense and packed scoring | Same assignments, native FDA and coverage as B0 on the same evidence in all four cases. B4 H agrees across its dense and packed routes |
| B4 pooling and recovered train supervision | Original injection under FP32 and CPU bfloat16 autocast, exact zero H for all-null candidates, finite gradients on partial matches and on the recovered context objective |
| Warmup and checkpoint workflows | Both variants validated at 2, 4, 6 and 7 for the seven-epoch fixture, recorded W&B validation metrics in the tracker double, and selected epoch 2 when it tied the later epochs |
| Checkpoint reconstruction | Exact interrupted CPU resume, strict model loads, variant mismatch rejection, source fingerprint rejection, and synthetic test retrieval/evaluation from `selected.yaml` in a fresh process |
| Config and lint | Same numerical recipe and calibration grid for both variants. Ruff and Git whitespace checks passed |

T9's AppleDouble sidecars affected four detection-cache tests and two directory-content assertions. The six reruns used an internal temporary directory. The fixture-only disk reserve was 8 MiB there because the volume had less than the normal 64 MiB reserve. Production disk-space checks stayed on the Proposed implementation.

## Existing data and caches

The frozen caches under `/Volumes/T9/referential-composition-retrieval/cache` passed detector, scene, FAFA image and FAFA query index checks against the pinned 37,107-image gallery. The check also loaded representative feature shards. FAFA query entries for 4,893 train, 1,799 val and 2,307 test queries matched the expected text and feature keys, and their feature files were present.

The old `train-supervision.json` has 17,000 identity rows and its key differs from the current `train-head-alignment-v3` signature. It remains at its original path. The default derived path is `cache/5d05c7d/train-supervision.json` for both variants, generated from the existing detections and train annotations.

Full CUDA training, live W&B and benchmark test retrieval remain to be verified in the GPU environment. The test split check above covered cache metadata and feature availability.
