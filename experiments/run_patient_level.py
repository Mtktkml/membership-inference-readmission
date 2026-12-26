"""Record-level versus patient-level leakage.

Several encounters can belong to one patient, but every defense here protects single records. Two
questions are answered for the undefended model, early stopping and DP-SGD:

  1. Does a random record-level split overstate or understate the leakage, because some non-members
     share a patient with a member? (``*_record`` against ``*_patient`` configurations, record-level
     metrics.)
  2. How much more does an attacker learn about a *patient* when it combines the scores of all of that
     patient's records (mean score)? (patient-level metrics of the ``*_patient`` configurations.)

The ``*_patient`` configurations use a patient-disjoint split: all encounters of a patient fall into
one block. Patient-level metrics are only defined there, because a patient is entirely a member or
entirely a non-member. ``*_multi`` metrics use only patients with at least two records in their block.

Run from the project root:  python -m experiments.run_patient_level --seeds 0 1 2 3 4
(the DP configuration is much faster in the CUDA environment)
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.attacks import ShadowAttack, loss_attack_scores
from src.data import protocol_split
from src.dp import DPConfig, train_dp_api
from src.metrics import attack_metrics, membership_auc
from src.models import TrainConfig, fit_query_api, set_seed
from src.patients import aggregate_by_group, load_patient_groups, patient_split

from .common import RunOptions, build_parser, dataset, parse_options, print_summary, run_grid

PUBLIC_SCALER_ROWS = 2000
BASE_CONFIGS = {
    "D0": TrainConfig(epochs=150),
    "D1a": TrainConfig(epochs=5),
    "D2_eps10": DPConfig(epsilon=10),
}
SPLITS = ("record", "patient")
CONFIGS = [f"{base}_{kind}" for base in BASE_CONFIGS for kind in SPLITS]


def patient_level(scores_in, scores_out, groups_in, groups_out) -> dict[str, float]:
    """AUC of telling member patients from non-member patients with the mean record score."""
    mean_in, count_in = aggregate_by_group(scores_in, groups_in)
    mean_out, count_out = aggregate_by_group(scores_out, groups_out)
    result = {"auc": membership_auc(mean_in, mean_out)}
    multi_in, multi_out = mean_in[count_in >= 2], mean_out[count_out >= 2]
    result["auc_multi"] = membership_auc(multi_in, multi_out) if min(len(multi_in), len(multi_out)) else float("nan")
    result["n_patients_in"] = float(len(mean_in))
    result["n_multi_in"] = float(len(multi_in))
    return result


def compute(name: str, seed: int, opts: RunOptions) -> dict:
    """Attack one model on a record-level or patient-disjoint split (``name`` is ``<model>_<split>``)."""
    base, kind = name.rsplit("_", 1)
    X, y, _ = dataset(opts.dataset)
    groups = load_patient_groups(len(X))
    cfg = replace(BASE_CONFIGS[base], hidden=opts.hidden)
    set_seed(seed)
    split = patient_split(groups, seed) if kind == "patient" else protocol_split(len(X), seed)

    if isinstance(cfg, DPConfig):
        scaler_ids = split.pool[:PUBLIC_SCALER_ROWS]
        train = lambda ids: train_dp_api(X, y, ids, cfg, scaler_ids=scaler_ids)[0]  # noqa: E731
    else:
        train = lambda ids: fit_query_api(X, y, ids, cfg)  # noqa: E731
    shadow = ShadowAttack(n_shadows=opts.n_shadows, seed=seed).fit(X, y, split.pool, train)
    target = train(split.members)

    p_in, p_out = target.predict_proba(X[split.members]), target.predict_proba(X[split.nonmembers])
    y_in, y_out = y[split.members], y[split.nonmembers]
    scores = {
        "loss": (loss_attack_scores(p_in, y_in), loss_attack_scores(p_out, y_out)),
        "shadow": (shadow.score(p_in, y_in), shadow.score(p_out, y_out)),
    }
    shared = float(np.isin(groups[split.nonmembers], groups[split.members]).mean())
    result = {"config": name, "seed": seed, "nonmembers_sharing_patient": shared}
    for attack, (s_in, s_out) in scores.items():
        record = attack_metrics(s_in, s_out)
        result.update({f"{k}_{attack}": v for k, v in record.items()})
        if kind == "patient":
            patient = patient_level(s_in, s_out, groups[split.members], groups[split.nonmembers])
            result.update({f"patient_{k}_{attack}": v for k, v in patient.items()})
    return result


def main() -> None:
    """Check the configuration names, run the grid and print the mean results."""
    args, opts = parse_options(build_parser(__doc__, "patient_level"))
    unknown = set(args.configs or ()) - set(CONFIGS)
    if unknown:
        raise SystemExit(f"unknown configurations: {sorted(unknown)}; choose from {CONFIGS}")
    run_grid(args.out, args.seeds, args.configs or CONFIGS, compute,
             workers=args.workers, threads=args.threads, opts=opts)
    print_summary(args.out, "config")


if __name__ == "__main__":
    main()
