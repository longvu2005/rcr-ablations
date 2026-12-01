"""Explicit model selections shared by the experiment CLI and provenance."""

from copy import deepcopy

MODEL_CLASSES = {
    "proposed": "rcr.proposed.nn.model:RCRModel",
    "simple_context": "rcr_ablations.variants.simple_context:SimpleContext",
}
VARIANT_IDS = {"proposed": "B0", "simple_context": "B4"}
REPLACEMENTS = {
    "proposed": {},
    "simple_context": {"reasoner": "per_subject_masked_mean_mlp"},
}


def configure_variant(cfg: dict, variant: str) -> dict:
    cfg = deepcopy(cfg)
    cfg.update(
        variant=variant,
        model_class=MODEL_CLASSES[variant],
        source_packages=["rcr_ablations"],
    )
    return cfg


def create_model(cfg: dict, **dimensions):
    from rcr.proposed.factory import create_model as create_rcr_model

    variant = cfg.get("variant", "proposed")
    if cfg.get("model_class", MODEL_CLASSES[variant]) != MODEL_CLASSES[variant]:
        raise ValueError("model_class disagrees with the selected ablation variant")
    return create_rcr_model(configure_variant(cfg, variant), **dimensions)
