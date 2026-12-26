"""D3: unlearning. A subset of the members asks to be forgotten after training.

Methods compared (per seed):
  - the original model and exact retraining without the forget set (the reference);
  - gradient ascent, gradient difference and over-unlearning with fixed initial settings;
  - gradient ascent, gradient difference and fine-tuning on the retained records with settings
    chosen on the validation block (see ``select``);
  - for every model, a relearning test: fine-tune it briefly on a few forgotten records and check
    whether the leakage on the other forgotten records comes back.

Leakage is the loss attack and the shadow-model attack (trained as against an undefended model, the
attacker not knowing that unlearning took place) on the forget set against the non-members; the
ideal AUC is 0.5. Utility is measured on the held-out test block.

Run from the project root:  python -m experiments.run_d3 --seeds 0 1 2 [--workers 3]
"""
from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src.attacks import ShadowAttack
from src.data import make_split, protocol_split
from src.metrics import attack_metrics, membership_auc, utility_metrics
from src.models import TrainConfig, fit_query_api, set_seed, to_tensors, train_mlp
from src.unlearning import finetune, per_example_loss, unlearn

from .common import RunOptions, build_parser, dataset, parse_options, print_summary, run_grid

N_FORGET = 500
N_VALIDATION = 1000
N_RELEARN = 50  # forgotten records used to try to bring the knowledge back
OVER_UNLEARNING_STEPS = 60
ACCURACY_TOLERANCE = 0.02  # a tuned method may lose at most this much validation accuracy

ASCENT_GRID = [
    {"learning_rate": lr, "max_steps": steps, "stop_at_validation": stop}
    for lr in (1e-4, 5e-4, 2e-3) for steps in (25, 50, 100, 200, 400) for stop in (True, False)
]
FINETUNE_GRID = [{"epochs": e, "learning_rate": lr} for e in (1, 2, 5, 10, 20) for lr in (1e-4, 1e-3)]


def _accuracy(model, data) -> float:
    """Share of correctly classified records of a ``(features, labels)`` block."""
    X, y = data
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def _probabilities(model, X) -> np.ndarray:
    """Class probabilities of the model as a NumPy array."""
    with torch.no_grad():
        return torch.softmax(model(X), 1).cpu().numpy()


def select(build, grid, forget, validation, original_validation_accuracy):
    """Pick the setting whose forget-set loss is closest to that of unseen records.

    Candidates are compared on the validation block only: the AUC between the forget set and the
    validation records should be near 0.5, and the validation accuracy may drop by at most
    ``ACCURACY_TOLERANCE``. If no candidate keeps the accuracy, the most accurate one is used.
    Returns ``(params, model, steps)``.
    """
    best = None
    for params in grid:
        model, steps = build(**params)
        gap = abs(membership_auc(-per_example_loss(model, *forget).cpu().numpy(),
                                 -per_example_loss(model, *validation).cpu().numpy()) - 0.5)
        accuracy = _accuracy(model, validation)
        feasible = accuracy >= original_validation_accuracy - ACCURACY_TOLERANCE
        # Tuples compare left to right: feasible candidates come first, then the smallest gap.
        key = (not feasible, gap if feasible else -accuracy)
        if best is None or key < best[0]:
            best = (key, params, model, steps)
    return best[1], best[2], best[3]


def compute(name: str, seed: int, opts: RunOptions) -> list[dict]:
    """All unlearning methods for one seed (``name`` is unused)."""
    X, y, _ = dataset(opts.dataset)
    set_seed(seed)
    if opts.legacy_split:
        split = make_split(len(X), seed, n_validation=N_VALIDATION)
    else:
        split = protocol_split(len(X), seed)
    forget_ids, retain_ids = split.forget_retain(N_FORGET)
    test_ids = split.test if len(split.test) else split.nonmembers
    # Normalisation statistics come from the retained records only.
    scaler = StandardScaler().fit(X[retain_ids])
    data = {
        block: to_tensors(scaler, X, y, ids)
        for block, ids in {
            "members": split.members,
            "forget": forget_ids,
            "retain": retain_ids,
            "nonmember": split.nonmembers,
            "validation": split.validation,
            "test": test_ids,
            "relearn": forget_ids[:N_RELEARN],
            "holdout": forget_ids[N_RELEARN:],  # forgotten records not used for relearning
        }.items()
    }
    cfg = TrainConfig(hidden=opts.hidden)

    timings: dict[str, float] = {}
    start = time.time()
    original = train_mlp(*data["members"], cfg)
    timings["D0 original"] = time.time() - start
    start = time.time()
    retrained = train_mlp(*data["retain"], cfg)
    timings["Exact retrain"] = time.time() - start

    inputs = (original, data["forget"], data["retain"], data["validation"])
    models: dict[str, tuple[torch.nn.Module, int, str]] = {
        "D0 original": (original, 0, ""),
        "Exact retrain": (retrained, 0, ""),
    }
    for method, kwargs in (
        ("Gradient ascent", {"use_retain": False}),
        ("Gradient difference", {"use_retain": True}),
        ("Over-unlearning", {"use_retain": False, "stop_at_validation": False, "max_steps": OVER_UNLEARNING_STEPS}),
    ):
        start = time.time()
        model, steps = unlearn(*inputs, **kwargs)
        timings[method] = time.time() - start
        models[method] = (model, steps, "pilot setting")

    original_validation_accuracy = _accuracy(original, data["validation"])
    for method, use_retain in (("Gradient ascent (tuned)", False), ("Gradient difference (tuned)", True)):
        params, model, steps = select(
            lambda **p: unlearn(*inputs, use_retain=use_retain, **p), ASCENT_GRID,
            data["forget"], data["validation"], original_validation_accuracy,
        )
        start = time.time()
        unlearn(*inputs, use_retain=use_retain, **params)  # time of the chosen setting alone
        timings[method] = time.time() - start
        models[method] = (model, steps, str(params))
    params, model, _ = select(
        lambda **p: (finetune(original, data["retain"], **p), p["epochs"]), FINETUNE_GRID,
        data["forget"], data["validation"], original_validation_accuracy,
    )
    start = time.time()
    finetune(original, data["retain"], **params)
    timings["Fine-tune on retain (tuned)"] = time.time() - start
    models["Fine-tune on retain (tuned)"] = (model, params["epochs"], str(params))

    # The attacker's shadow models copy the undefended recipe; it does not know about the unlearning.
    shadow = ShadowAttack(n_shadows=opts.n_shadows, seed=seed).fit(
        X, y, split.pool, lambda ids: fit_query_api(X, y, ids, cfg)
    )

    X_f, y_f = data["forget"]
    X_n, y_n = data["nonmember"]
    X_h, y_h = data["holdout"]
    X_t, y_t = data["test"]
    rows = []
    for method, (model, steps, params) in models.items():
        loss_forget = per_example_loss(model, X_f, y_f).cpu().numpy()
        loss_retain = per_example_loss(model, *data["retain"]).cpu().numpy()
        loss_non = per_example_loss(model, X_n, y_n).cpu().numpy()
        loss_holdout = per_example_loss(model, X_h, y_h).cpu().numpy()
        forget = attack_metrics(-loss_forget, -loss_non)
        shadow_forget = attack_metrics(
            shadow.score(_probabilities(model, X_f), y_f.cpu().numpy()),
            shadow.score(_probabilities(model, X_n), y_n.cpu().numpy()),
        )
        utility = utility_metrics(_probabilities(model, X_t), y_t.cpu().numpy())

        # Relearning test: fine-tune on a few forgotten records, then look at the others.
        relearned = finetune(model, data["relearn"], epochs=10, learning_rate=1e-3, batch_size=25)
        loss_holdout_after = per_example_loss(relearned, X_h, y_h).cpu().numpy()
        rows.append(
            {
                "method": method,
                "seed": seed,
                "auc_forget": forget["auc"],
                "tpr_fpr1_forget": forget["tpr_fpr1"],
                "tpr_fpr01_forget": forget["tpr_fpr01"],
                "adv_forget": forget["adv"],
                "auc_forget_shadow": shadow_forget["auc"],
                "tpr_fpr1_forget_shadow": shadow_forget["tpr_fpr1"],
                "adv_forget_shadow": shadow_forget["adv"],
                "auc_retain": attack_metrics(-loss_retain, -loss_non)["auc"],
                "test_acc": utility["acc"],
                "test_f1": utility["f1"],
                "test_roc_auc": utility["roc_auc"],
                "loss_forget": float(loss_forget.mean()),
                "loss_nonmember": float(loss_non.mean()),
                "auc_holdout": membership_auc(-loss_holdout, -loss_non),
                "auc_holdout_after_relearn": membership_auc(-loss_holdout_after, -loss_non),
                "unlearning_steps": steps,
                "seconds": round(timings.get(method, 0.0), 2),
                "params": params,
            }
        )
    return rows


def main() -> None:
    """Run every unlearning method for the requested seeds and print the mean results."""
    args, opts = parse_options(build_parser(__doc__, "d3", with_configs=False))
    run_grid(args.out, args.seeds, ["D3"], compute, workers=args.workers, threads=args.threads, opts=opts)
    print_summary(args.out, "method")


if __name__ == "__main__":
    main()
