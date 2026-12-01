# Integration and experimental scope

The base is Proposed commit `5d05c7dfe71c1574f65aa26cec1044ba6515a48c`. The submodule gitlink records the integration revision. Both variants take the numerical recipe from the pinned `configs/proposed.yaml`.

The Proposed factory constructs the original `RCRModel` for `proposed` and a subclass for `simple_context`. The trainer constructs the model with the shared binding used during warmup, then the original split procedure creates the context binding. Retrieval reconstructs that binding phase, native feature dimensions, LoRA policy and model class from the checkpoint. The loader uses strict state matching. Metadata-free native checkpoints retain the Proposed compatibility rules. Checkpoints from the previous ablation architecture need a new run on this base.

## Context scoring

```text
encode_query / reassign_query
  -> shared grounding and composition
  -> reasoner.encode_condition -> QueryEncoding.condition
  -> shared Subject conditions for the native FAFA token read

score_target / score_context / packed ranking / context loss
  -> shared identity assignment and native token alignment
  -> score_aligned_context
  -> assigned native FAFA token read, EvidenceBinding and TargetPersonBuilder
  -> learned null_person for selected unmatched members
  -> reasoner -> H
```

B4 uses Proposed's `encode_condition` interface to put one masked mean of composed mention tokens per Subject into `QueryEncoding.condition`. Query selection, candidate expansion and recovered train supervision use the original data class and preserve these means. The independent `subject_condition` field still drives the upstream native token read.

The scorer applies the original residual injection and collects a masked mean of the resulting people per Subject. Empty pools are zero. The MLP takes `[reference CLS, a_1, p_1, a_2, p_2, …]` in slot order, padded to the model's Subject capacity. One head serves INDIVIDUAL, GROUP, DUAL and RELATIONAL. The head has two linear layers with a GELU and a hidden width equal to the token dimension. It retains the original injection dropout and normalization. The learned missing-match token contributes to partial-match scores. All-null candidates have FP32 H equal to zero, consistent with Proposed's packed scorer skipping those candidates.

## Shared experiment hooks

| Proposed file | Integration |
| --- | --- |
| `src/rcr/proposed/factory.py` | Model construction, model metadata and source package fingerprints |
| `src/rcr/proposed/train.py` | Shared factory, checkpoint metadata and resume variant validation |
| `src/rcr/proposed/retrieve.py` | Variant validation and checkpoint-authoritative construction |
| `src/rcr/proposed/resume.py` | Include optional experiment source packages in the resume signature |

The parent records the base revision, integration revision and per-file source fingerprints in its run manifest. Matching, FDA, coverage, validation calendar, calibration and final replay use Proposed's implementation.
