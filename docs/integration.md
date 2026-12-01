# Publish and update the GPU checkout

The Proposed integration branch is `feature/simple-context-5d05c7d`. Its hook commit `f02facfb9246d13c7d89bda6f45125bce6651e29` descends directly from `5d05c7dfe71c1574f65aa26cec1044ba6515a48c`. The parent repository pins the hook commit as the `third_party/rcr` gitlink.

```bash
git -C third_party/rcr status --short --branch
git -C third_party/rcr log -2 --oneline
git ls-tree HEAD third_party/rcr
git status --short --branch
```

## Publish after review

Push the submodule branch first so the parent gitlink is fetchable.

```bash
git -C third_party/rcr push -u origin feature/simple-context-5d05c7d
git push -u origin feature/simple-context-5d05c7d
```

## Update on GPU

Run from the GPU clone of `rcr-ablations`. On later updates, switch to the existing local branch and fast-forward it from its remote.

```bash
git status --short --branch
git fetch origin
git switch --track origin/feature/simple-context-5d05c7d
git submodule sync --recursive
git submodule update --init --recursive
git -C third_party/rcr rev-parse HEAD
python -m pip install -e 'third_party/rcr[proposed]' -e .
```

With the Proposed GPU Python environment active, point both runs at the same existing assets. Set `RCR_ASSETS` to the directory holding the prepared `cache/` and `dataset/` folders. The default final annotations come from the pinned submodule. The trainer generates the versioned supervision file from the existing detections.

```bash
RCR_ASSETS=/absolute/path/to/referential-composition-retrieval
RCR_SEED=0
for variant in proposed simple_context; do
  python -m rcr_ablations.run train --variant "$variant" --seed "$RCR_SEED" \
    --set "data.image_root=$RCR_ASSETS/dataset/data/raw/images" \
          "data.detection_cache=$RCR_ASSETS/cache/detections" \
          "data.scene_cache=$RCR_ASSETS/cache/scene" \
          "data.fafa_image_cache=$RCR_ASSETS/cache/person-images" \
          "data.fafa_query_cache=$RCR_ASSETS/cache/person-queries" \
    || break
done
```

Refer to `runs/ablations/5d05c7d/proposed/seed0/selected.yaml` and `runs/ablations/5d05c7d/simple_context/seed0/selected.yaml` for the validation-selected artifacts.
