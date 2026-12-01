"""Exercise Simple Context at both of Proposed's reasoner entry points."""

import pytest
import torch
from tests.helpers import TinyCache, _only_loss
from tests.test_training import _two_subject_context_batch

from rcr.proposed.losses import compute_loss
from rcr.proposed.nn.model import RCRModel
from rcr.proposed.nn.reasoning import FineReasoner
from rcr.proposed.ranking import _score_target_components
from rcr.proposed.scores import POOLING_MODES
from rcr_ablations.factory import configure_variant, create_model
from rcr_ablations.variants.simple_context import SimpleContextReasoner

SUBJECT_FIELDS = (
    "selections",
    "selection_mask",
    "subject_pos",
    "subject_mask",
    "fafa_query",
)
QUERY_FIELDS = (
    *SUBJECT_FIELDS,
    "query_scene",
    "query_persons",
    "query_boxes",
    "change",
    "patch_hw",
    "change_mask",
    "query_person_mask",
    "subject_token_mask",
)


def make_model(variant, *, shared_binding=False, **kwargs):
    torch.manual_seed(7)
    cfg = configure_variant(
        {
            "model": {
                "dim": 8,
                "identity_dim": 6,
                "num_heads": 2,
                "context_person_tokens": True,
                "fine_matching": {"identity_threshold": 0.95},
                **kwargs,
            }
        },
        variant,
    )
    return create_model(
        cfg,
        input_dim=8,
        person_input_dim=8,
        native_input_dim=5,
        shared_binding=shared_binding,
    ).eval()


def encode(model, features):
    return model.encode_query(
        **{key: features[key] for key in QUERY_FIELDS if key in features}
    )


def reassign(model, query, features, membership):
    return model.reassign_query(
        query,
        features["query_persons"],
        features["query_person_mask"],
        membership,
        **{
            key: features.get(key)
            for key in (
                "change",
                "subject_pos",
                "change_mask",
                "subject_token_mask",
                "subject_ids",
            )
        },
    )


def score(model, query, features):
    return model.score_target(
        query,
        features["target_scene"],
        features["target_persons"],
        features["target_boxes"],
        features["patch_hw"],
        features["target_mask"],
        fafa_targets=features["fafa_targets"],
        return_details=True,
    )


@pytest.mark.parametrize("shared_binding", [False, True])
def test_simple_context_only_replaces_reasoner(shared_binding):
    full = make_model("proposed", shared_binding=shared_binding)
    rng = torch.get_rng_state()
    simple = make_model("simple_context", shared_binding=shared_binding)
    assert torch.equal(torch.get_rng_state(), rng)
    assert type(full) is RCRModel
    assert type(full.reasoner) is FineReasoner
    assert type(simple.reasoner) is SimpleContextReasoner
    assert simple.binding_shared == full.binding_shared == shared_binding
    assert simple.score_aligned_context.__func__ is RCRModel.score_aligned_context
    assert simple.reassign_query.__func__ is RCRModel.reassign_query

    simple_state = simple.state_dict()
    for key, value in full.state_dict().items():
        if not key.startswith("reasoner.") or key.startswith("reasoner.norm_cross."):
            torch.testing.assert_close(simple_state[key], value, rtol=0, atol=0)
    assert set(simple.reasoner.state_dict()) == {
        "norm_cross.weight",
        "norm_cross.bias",
        "score.0.weight",
        "score.0.bias",
        "score.2.weight",
        "score.2.bias",
    }
    if shared_binding:
        assert simple.split_reasoning_binding()
        assert full.split_reasoning_binding()
        assert not simple.binding_shared and not full.binding_shared


@pytest.mark.parametrize(
    "members",
    [
        [[0.9, 0, 0]],
        [[0.9, 0.5, 0]],
        [[0.9, 0, 0], [0, 0.5, 0]],
        [[0.9, 0, 0], [0, 0, 0.5]],
    ],
    ids=["INDIVIDUAL", "GROUP", "DUAL", "RELATIONAL"],
)
@torch.inference_mode()
def test_direct_and_packed_scores_share_assignment_fda_and_coverage(features, members):
    data = features | {key: features[key][:, : len(members)] for key in SUBJECT_FIELDS}
    mask = torch.tensor([[True, False, True], [False, False, False]])
    data["target_mask"] = mask
    for key in ("target_persons", "target_boxes"):
        data[key] = data[key].masked_fill(~mask[..., None], torch.nan)
    data["fafa_targets"] = data["fafa_targets"].masked_fill(
        ~mask[..., None, None], torch.nan
    )

    cache = TinyCache()
    cache.persons, cache.boxes, cache.mask = (
        data["target_persons"],
        data["target_boxes"],
        mask,
    )
    cache.scenes = data["target_scene"]
    cache.load_scenes = lambda rows: cache.scenes[rows]
    cache.native_targets = lambda rows, width: data["fafa_targets"][rows, :width]
    membership = torch.tensor(members)[None].expand(2, -1, -1)
    rows = torch.arange(len(mask))
    outputs = []
    for variant in ("proposed", "simple_context"):
        model = make_model(variant)
        # Exercise the native FAFA read with a nonzero residual.
        model.context_token_output.weight.fill_(0.05)
        query = reassign(model, encode(model, data), data, membership).select(0)
        calls = []

        def capture(_module, args, kwargs, records=calls):
            records.append((len(args[0]), kwargs["layout"] is not None))

        model.reasoner.register_forward_pre_hook(capture, with_kwargs=True)
        direct = score(model, query.repeat_candidates(len(rows)), data)
        packed = _score_target_components(
            query,
            cache,
            model,
            torch.device("cpu"),
            rows,
            2,
            "subject_mean",
            prefetch_batches=1,
        )
        # The two candidates reach the dense head, only the matched row is packed.
        assert calls == [(2, False), (1, True)]
        assert direct["context"].dtype == torch.float32
        assert direct["context"].isfinite().all()
        assert direct["context"][1] == packed["context"][1] == 0
        assert direct["coverage"][0] > 0 and direct["coverage"][1] == 0
        for key, value in packed.items():
            torch.testing.assert_close(value, direct[key])
        outputs.append(direct)

    full, simple = outputs
    for key in (
        "membership",
        "matched_indices",
        "coverage",
        "subject_coverage",
        *(f"binding_{mode}" for mode in POOLING_MODES),
    ):
        torch.testing.assert_close(simple[key], full[key], rtol=0, atol=0)


@pytest.mark.parametrize("amp", [False, True])
def test_pools_use_composed_mentions_and_full_injection_under_autocast(amp, features):
    data = features | {
        "change_mask": torch.tensor(
            [[True, True, False, True, True], [True, False, True, True, True]]
        ),
        "subject_token_mask": torch.tensor(
            [[[0, 1, 1, 0, 1], [1, 0, 0, 1, 0]], [[0, 1, 0, 0, 0], [0, 0, 0, 1, 1]]],
            dtype=torch.bool,
        ),
        "target_mask": torch.tensor([[True, False, True], [False, False, False]]),
    }
    membership = torch.tensor([[[0.9, 0.5, 0], [0, 0, 0.7]], [[0.9, 0, 0], [0, 0, 0]]])
    full = make_model("proposed", dropout=0.2).train()
    simple = make_model("simple_context", dropout=0.2).train()
    injected, head_inputs, outputs, queries = [], [], [], []

    def capture_injection(_module, _args, output):
        injected.append(output)

    def capture_head_input(_module, args):
        head_inputs.append(args[0])

    full.reasoner.norm_cross.register_forward_hook(capture_injection)
    simple.reasoner.score.register_forward_pre_hook(capture_head_input)
    with torch.no_grad():
        for model in (full, simple):
            model.null_person.copy_(torch.linspace(-1, 1, 8))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        for model in (full, simple):
            torch.manual_seed(17)
            query = encode(model, data)
            torch.manual_seed(19)
            query = reassign(model, query, data, membership)
            queries.append(query)
            torch.manual_seed(23)
            outputs.append(score(model, query, data))

    full_query, query = queries
    torch.testing.assert_close(query.reference, full_query.reference, rtol=0, atol=0)
    assert outputs[1]["matched_indices"].tolist() == [[0, -1, 2], [-1, -1, -1]]
    text, people = query.reference[:, 1:6], injected[0][:, 6:]
    zero = text.new_zeros(8)
    expected = torch.stack(
        (
            torch.cat(
                (
                    query.reference[0, 0],
                    text[0, [1, 4]].mean(0),
                    people[0, :2].mean(0),
                    text[0, [0, 3]].mean(0),
                    people[0, 5],
                )
            ),
            torch.cat((query.reference[1, 0], zero, people[1, 0], zero, zero)),
        )
    )
    torch.testing.assert_close(head_inputs[0], expected, rtol=0, atol=0)
    raw = outputs[1]["context"]
    assert raw.dtype == torch.float32 and raw[1] == 0 and raw.isfinite().all()
    raw.sum().backward()
    assert simple.null_person.grad.isfinite().all()
    assert simple.null_person.grad.abs().sum() > 0


def test_recovered_supervision_trains_simple_context_and_native_read(
    objective_batch, monkeypatch
):
    _, original = objective_batch
    model = make_model("simple_context", fine_matching={"identity_threshold": 1.0})
    batch = _two_subject_context_batch(original)
    monkeypatch.setattr(
        model.grounding,
        "forward",
        lambda *args, **kwargs: torch.tensor([[[-20.0, 20.0], [20.0, -20.0]]]),
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        total, parts = compute_loss(
            model, batch, (2, 2), **_only_loss("context"), context_batch_size=1
        )
    assert torch.isfinite(total) and total > 0
    assert parts["context_active_fraction"] == 1
    total.backward()
    for parameter in (
        model.reasoner.score[0].weight,
        model.context_token_output.weight,
    ):
        assert parameter.grad.isfinite().all() and parameter.grad.abs().sum() > 0
