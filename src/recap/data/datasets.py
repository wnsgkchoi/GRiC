"""TDC ADMET endpoint registry (22 benchmark datasets + their metrics)."""

from __future__ import annotations

ADMET_DATASETS: tuple[str, ...] = (
    "caco2_wang",
    "hia_hou",
    "pgp_broccatelli",
    "bioavailability_ma",
    "lipophilicity_astrazeneca",
    "solubility_aqsoldb",
    "bbb_martins",
    "ppbr_az",
    "vdss_lombardo",
    "cyp2d6_veith",
    "cyp3a4_veith",
    "cyp2c9_veith",
    "cyp2d6_substrate_carbonmangels",
    "cyp3a4_substrate_carbonmangels",
    "cyp2c9_substrate_carbonmangels",
    "half_life_obach",
    "clearance_microsome_az",
    "clearance_hepatocyte_az",
    "herg",
    "ames",
    "dili",
    "ld50_zhu",
)

# Evaluation metric per endpoint, per TDC ADMET_Group definitions.
METRICS: dict[str, str] = {
    # regression — error
    "caco2_wang": "mae",
    "lipophilicity_astrazeneca": "mae",
    "solubility_aqsoldb": "mae",
    "ppbr_az": "mae",
    "ld50_zhu": "mae",
    # regression — rank correlation
    "vdss_lombardo": "spearman",
    "half_life_obach": "spearman",
    "clearance_microsome_az": "spearman",
    "clearance_hepatocyte_az": "spearman",
    # binary classification — ROC-AUC
    "hia_hou": "roc-auc",
    "pgp_broccatelli": "roc-auc",
    "bioavailability_ma": "roc-auc",
    "bbb_martins": "roc-auc",
    "cyp3a4_substrate_carbonmangels": "roc-auc",
    "herg": "roc-auc",
    "ames": "roc-auc",
    "dili": "roc-auc",
    # binary classification — PR-AUC (imbalanced)
    "cyp2d6_veith": "pr-auc",
    "cyp3a4_veith": "pr-auc",
    "cyp2c9_veith": "pr-auc",
    "cyp2d6_substrate_carbonmangels": "pr-auc",
    "cyp2c9_substrate_carbonmangels": "pr-auc",
}

DEFAULT_SEEDS: tuple[int, ...] = tuple(range(30))


def metric_for(dataset: str) -> str:
    if dataset not in METRICS:
        raise ValueError(f"Unknown ADMET dataset: {dataset}")
    return METRICS[dataset]


def parse_datasets(raw: str) -> list[str]:
    if raw == "all":
        return list(ADMET_DATASETS)
    names = [p.strip() for p in raw.split(",") if p.strip()]
    unknown = sorted(set(names) - set(ADMET_DATASETS))
    if unknown:
        raise ValueError(f"Unknown ADMET dataset(s): {unknown}")
    return names


def parse_seeds(raw: str) -> list[int]:
    raw = raw.strip()
    if ":" in raw:
        start, stop = (int(x) for x in raw.split(":", 1))
        if stop <= start:
            raise ValueError("seed range stop must exceed start")
        return list(range(start, stop))
    return [int(p) for p in raw.split(",") if p.strip()]
