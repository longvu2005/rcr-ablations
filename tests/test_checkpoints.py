"""Exercise the real trainer, resumable state, validation, calibration and retrieval."""

import copy
import json
import os
import signal
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from tests.helpers import TextBackbone, Tokenizer
from tests.test_training import _equal

from rcr.common.config import load_config, save_config
from rcr.common.io import sha256_file
from rcr.proposed import retrieve as retrieval
from rcr.proposed import train as training
from rcr.proposed.factory import (
    create_model,
    model_metadata,
    source_fingerprints,
    validate_checkpoint_model,
)
from rcr.proposed.nn.encoders import TextEncoder
from rcr.proposed.resume import TrainingProgress, resume_signature, verify_resume
from rcr_ablations.config import RCR_ROOT, ROOT
from rcr_ablations.factory import MODEL_CLASSES, configure_variant
from rcr_ablations.provenance import experiment_metadata, write_run_manifest
from rcr_ablations.variants.simple_context import SimpleContextReasoner

VARIANTS = tuple(MODEL_CLASSES)


def _test_in_fresh_process(config_path, variant):
    from tests.helpers import _add_gallery_image, _sample
    from tools.run import main

    from rcr.evaluation import runner as evaluation
    from tests.conftest import tiny_training_run

    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(RCR_ROOT)
        _, cache, _, _ = tiny_training_run.__wrapped__(Path(config_path).parent, patch)
        data = training.load_rcr_data(None)
        for image in ("tq", "ta", "tn"):
            _add_gallery_image(cache, data, image, "test")
        sample = _sample("synthetic-test", "tq", "ta")
        data.samples.append(sample)
        data.samples_by_id[sample["sample_id"]] = sample
        data.splits["test"] = [sample["sample_id"]]
        cache.load_scenes = lambda rows: cache.scenes[rows]
        patch.setattr(retrieval, "load_rcr_data", lambda *args: data)
        patch.setattr(evaluation, "load_rcr_data", lambda *args: data)
        patch.setattr(retrieval, "GalleryCache", lambda **kwargs: cache)
        patch.setattr(retrieval, "check_cache_config", lambda *args: None)
        patch.setattr(retrieval, "check_query_text_config", lambda *args: None)
        rank = retrieval.retrieve_rankings
        packed_calls = []

        def observe(samples, cache, tokenizer, text, model, *args, **kwargs):
            assert isinstance(model.reasoner, SimpleContextReasoner) == (
                variant == "simple_context"
            )

            def capture(_module, _args, kwargs):
                packed_calls.append(kwargs["layout"] is not None)

            model.reasoner.register_forward_pre_hook(capture, with_kwargs=True)
            return rank(samples, cache, tokenizer, text, model, *args, **kwargs)

        patch.setattr(retrieval, "retrieve_rankings", observe)
        ranking = main(["retrieve", "--config", config_path, "--split", "test"])
        assert ranking["sample_ids"] == ["synthetic-test"] and any(packed_calls)
        assert ranking["provenance"]["config"]["variant"] == variant
        metrics = main(["evaluate", "--config", config_path, "--split", "test"])
        assert metrics["overall"]["num_queries"] == 1


def _run_synthetic_test_subprocess(path, variant):
    pythonpath = os.pathsep.join(
        map(str, (ROOT / "tests", ROOT / "src", RCR_ROOT / "src", RCR_ROOT))
    )
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\nfrom test_checkpoints import _test_in_fresh_process\n"
            "_test_in_fresh_process(*sys.argv[1:])",
            str(path),
            variant,
        ],
        cwd=RCR_ROOT,
        env={**os.environ, "PYTHONPATH": pythonpath},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert process.returncode == 0, process.stdout + process.stderr


def test_training_cli_writes_complete_run_manifest(pipeline_run, tmp_path):
    from rcr_ablations import run

    cfg, _, _, _ = pipeline_run
    cfg["retrieval"]["top_m"] = 500
    cfg["candidate_ks"] = [500]
    cfg["evaluation"]["calibration"] = {
        "coverage_weights": [0.04],
        "context_weights": [0.1],
        "fine_coarse_weights": [0.15],
    }
    cfg["person_encoder"]["fafa_config"] = str(tmp_path / "unused-fafa.yaml")
    path = tmp_path / "train.yaml"
    save_config(path, cfg)
    result = run.main(["train", "--config", str(path), "--variant", "simple_context"])
    manifest = json.loads((result.parent / "manifest.json").read_text())
    assert manifest["model_metadata"]["experiment"]["variant_id"] == "B4"
    assert manifest["model_metadata"]["experiment"]["replacement_components"] == {
        "reasoner": "per_subject_masked_mean_mlp",
    }
    assert manifest["effective_config"]["train"]["seed"] == cfg["train"]["seed"]
    assert "experiment" in load_config(result.parent / "config.yaml")
    digest = sha256_file(result.parent / "last.pt")
    assert run.main(["train", "--resume", str(result.parent / "last.pt")]) == result
    assert sha256_file(result.parent / "last.pt") == digest


@pytest.mark.parametrize(
    ("variant", "enabled"),
    [("proposed", True), ("simple_context", True), ("proposed", False)],
    ids=["B0", "B4", "disabled"],
)
def test_training_cli_validation_schedule(
    variant, enabled, pipeline_run, tmp_path, monkeypatch
):
    from rcr_ablations.run import main

    cfg, cache, tracking, _ = pipeline_run
    cfg["train"].update(epochs=7, context_warmup_epochs=4)
    cfg["model"]["fine_matching"].update(
        background_logit=-8.0, selection_threshold=0.0001, identity_threshold=-1.0
    )
    cfg["evaluation"].update(
        enabled=enabled,
        every_epochs=2,
        calibration={
            "coverage_weights": [0.04],
            "context_weights": [0.0, 0.1],
            "fine_coarse_weights": [0.15],
        },
    )
    cfg["retrieval"]["top_m"] = 500
    cfg["candidate_ks"] = [500]
    cfg["person_encoder"]["fafa_config"] = str(tmp_path / "unused-fafa.yaml")
    config_path = tmp_path / "train.yaml"
    save_config(config_path, cfg)
    # Equal scene features leave the positive as the only candidate with a match.
    positive, negative = cache.by_id["va"], cache.by_id["vn"]
    cache.scenes[negative] = cache.scenes[positive]
    cache.mask[negative] = False
    layouts = []
    forward = SimpleContextReasoner.forward

    def observe(self, *args, **kwargs):
        layouts.append(kwargs["layout"])
        return forward(self, *args, **kwargs)

    monkeypatch.setattr(SimpleContextReasoner, "forward", observe)

    checkpoint = main(["train", "--config", str(config_path), "--variant", variant])
    root = checkpoint.parent
    history = [
        json.loads(line) for line in (root / "history.jsonl").read_text().splitlines()
    ]
    epochs = [2, 4, 6, 7] if enabled else []
    if variant == "simple_context":
        assert sum(layout is not None for layout in layouts) >= len(epochs)
    assert [row["epoch"] for row in history if "val_checkpoint_score" in row] == epochs
    val_logs = [row for row in tracking.logs if "val/checkpoint_score" in row]
    assert [row["epoch"] for row in val_logs] == epochs
    assert [row["epoch/warmup"] for row in val_logs] == [epoch <= 4 for epoch in epochs]
    assert [row["context_weight"] for row in history] == [0.0] * 4 + [1.0] * 3
    artifacts = root / "evaluation"
    assert sorted(path.name for path in artifacts.glob("epoch_*")) == [
        f"epoch_{epoch:03d}" for epoch in epochs
    ]
    if not enabled:
        assert checkpoint.name == "last.pt"
        assert not (root / "best.pt").exists()
        assert not (root / "selected.yaml").exists()
        return

    for epoch in epochs:
        directory = artifacts / f"epoch_{epoch:03d}"
        assert (directory / "val_metrics.json").is_file()
        assert (directory / "summary.csv").is_file()
        calibration = json.loads((directory / "selection.json").read_text())
        assert calibration["epoch"] == epoch and calibration["split"] == "val"
        assert calibration["num_candidates"] == 2
    assert checkpoint.name == "best.pt"
    best = torch.load(checkpoint, weights_only=True)
    assert best["epoch"] == best["best_epoch"] == tracking.summary["best_epoch"] == 2
    assert best["model_metadata"]["variant"] == variant
    selected = load_config(root / "selected.yaml")
    assert selected["split"] == "val"
    assert selected["selected_checkpoint_sha256"] == sha256_file(checkpoint)
    rankings = torch.load(root / "selected/val/rankings.pt", weights_only=True)
    assert rankings["sample_ids"] == ["val"]
    assert set(rankings["gallery_ids"]) == {"vq", "va", "vn"}


@pytest.mark.parametrize("variant", VARIANTS)
def test_train_resume_strict_load_validate_and_retrieve(
    variant, pipeline_run, monkeypatch
):
    cfg, cache, _, _ = pipeline_run
    cfg = configure_variant(cfg, variant)
    cfg["train"].update(epochs=2, context_warmup_epochs=1)
    cfg["model"]["fine_matching"].update(
        background_logit=-8.0, selection_threshold=0.0001, identity_threshold=-1.0
    )
    cfg["train"]["sampling"].update(
        warmup_epochs=1,
        identity_fraction=1.0,
        hard_fraction=0,
        semantic_hard_fraction=0.5,
    )
    cfg["evaluation"]["calibration"] = {
        "coverage_weights": [0.04],
        "context_weights": [0.1],
        "fine_coarse_weights": [0.15],
    }
    cfg["experiment"] = experiment_metadata(cfg)
    reference_cfg = copy.deepcopy(cfg)
    reference_cfg["output"]["dir"] += "-reference"
    reference = training.train(reference_cfg)
    expected = torch.load(reference.parent / "last.pt", weights_only=True)
    compute = training.compute_loss

    def pause(*args, **kwargs):
        result = compute(*args, **kwargs)
        signal.raise_signal(signal.SIGTERM)
        return result

    with monkeypatch.context() as interrupted:
        interrupted.setattr(training, "compute_loss", pause)
        training.train(cfg)
    root = Path(cfg["output"]["dir"])
    pending = torch.load(root / "last.pt", weights_only=True)
    assert pending["training_state"]["progress"]["global_step"] == 1
    result = training.train(cfg, resume="auto")
    actual = torch.load(root / "last.pt", weights_only=True)
    for key in ("model", "text_encoder", "best_epoch", "best_score"):
        _equal(actual[key], expected[key])
    for key in ("optimizer", "scaler", "rng"):
        _equal(actual["training_state"][key], expected["training_state"][key])
    assert (root / "history.jsonl").read_text() == (
        reference.parent / "history.jsonl"
    ).read_text()
    mined = json.loads((root / "hard_negatives.json").read_text())
    assert mined["mining"] == "coarse_then_fine"
    assert mined["retrieval"]["context_weight"] == 0
    assert actual["model_metadata"]["variant"] == variant
    assert actual["model_metadata"]["model_class"] == MODEL_CLASSES[variant]
    assert (
        "rcr_ablations"
        in actual["training_state"]["signature"]["source_packages_sha256"]
    )
    assert actual["model_metadata"]["experiment"]["proposed"]["commit"]
    assert actual["model_metadata"]["experiment"]["ablations"]["source"]["sha256"]
    restored = create_model(
        actual["config"],
        input_dim=actual["input_dim"],
        person_input_dim=actual["person_input_dim"],
        native_input_dim=actual["native_input_dim"],
        global_dim=actual["global_dim"],
        max_subjects=actual["model"]["composition.role.weight"].shape[0],
        shared_binding=actual["binding_shared"],
    )
    restored.load_state_dict(actual["model"], strict=True)
    invalid = dict(actual["model"])
    invalid.pop("composition.role.weight")
    with pytest.raises(RuntimeError, match="Missing key"):
        restored.load_state_dict(invalid, strict=True)
    assert result.name == "best.pt"
    write_run_manifest(root)
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["model_metadata"] == actual["model_metadata"]
    assert manifest["checkpoints"]["last.pt"] == sha256_file(root / "last.pt")
    selected = load_config(root / "selected.yaml")
    assert selected["variant"] == variant
    assert selected["selected_retrieval"]["top_m"] == 2  # Tiny synthetic gallery only.
    data = training.load_rcr_data(None)
    monkeypatch.setattr(retrieval, "load_rcr_data", lambda *args: data)
    monkeypatch.setattr(retrieval, "GalleryCache", lambda **kwargs: cache)
    monkeypatch.setattr(retrieval, "check_cache_config", lambda *args: None)
    monkeypatch.setattr(retrieval, "check_query_text_config", lambda *args: None)
    monkeypatch.setattr(
        retrieval,
        "load_text_modules",
        lambda *args, **kwargs: (Tokenizer(), TextEncoder(TextBackbone(), dim=6)),
    )
    output = retrieval.retrieve(selected)
    assert output["sample_ids"] == ["val"]
    assert output["provenance"]["config"]["variant"] == variant
    assert torch.isfinite(output["context"]).all()
    _run_synthetic_test_subprocess(root / "selected.yaml", variant)
    digest = sha256_file(root / "last.pt")
    wrong = configure_variant(
        cfg, "simple_context" if variant == "proposed" else "proposed"
    )
    with pytest.raises(ValueError, match="checkpoint variant"):
        training.train(wrong, resume="auto")
    assert sha256_file(root / "last.pt") == digest
    with pytest.raises(FileExistsError, match="already exists"):
        training.train(cfg)


@pytest.mark.parametrize("saved_variant", VARIANTS)
@pytest.mark.parametrize("requested_variant", VARIANTS)
def test_saved_metadata_selects_variant_and_rejects_mismatch(
    saved_variant, requested_variant
):
    cfg = configure_variant({"model": {}}, saved_variant)
    checkpoint = {"config": cfg, "model_metadata": model_metadata(cfg)}
    request = configure_variant({"model": {}}, requested_variant)
    if saved_variant == requested_variant:
        validate_checkpoint_model(request, checkpoint)
    else:
        with pytest.raises(ValueError, match="checkpoint variant"):
            validate_checkpoint_model(request, checkpoint)
    validate_checkpoint_model({}, checkpoint)
    checkpoint["model_metadata"] = {**checkpoint["model_metadata"], "variant": "broken"}
    with pytest.raises(ValueError, match="metadata disagrees"):
        validate_checkpoint_model({}, checkpoint)


def test_legacy_proposed_checkpoint_still_retrieves(saved_pipeline):
    cfg, _, _ = saved_pipeline
    path = Path(cfg["checkpoint"])
    checkpoint = torch.load(path, weights_only=True)
    checkpoint.pop("model_metadata")
    torch.save(checkpoint, path)
    output = retrieval.retrieve(cfg)
    assert output["provenance"]["method"] == "proposed"


def test_resume_hashes_source_files_from_disk(pipeline_run, tmp_path, monkeypatch):
    cfg, cache, _, _ = pipeline_run
    cfg = configure_variant(cfg, "simple_context")
    assert "rcr_ablations" in source_fingerprints(cfg)
    package = tmp_path / "experiment_integrity_test"
    package.mkdir()
    (package / "__init__.py").write_text("")
    source = package / "replacement.py"
    source.write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    cfg["source_packages"] = ["experiment_integrity_test"]
    data = training.load_rcr_data(None)
    signature = resume_signature(cfg, data, cache, torch.device("cpu"), False)
    checkpoint = {
        "training_state": {
            "signature": signature,
            "progress": asdict(TrainingProgress()),
        }
    }
    verify_resume(checkpoint, signature)
    source.write_text("VALUE = 2\n")
    current = resume_signature(cfg, data, cache, torch.device("cpu"), False)
    with pytest.raises(ValueError, match="source_packages_sha256"):
        verify_resume(checkpoint, current)
