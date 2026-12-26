"""D1 deepened: leakage and utility as a function of the number of training epochs.

For each regularisation variant, the target and its shadow models are trained once for the longest
epoch count and snapshotted at every epoch in the grid, so one run yields a whole curve. The
early-stopping epoch is chosen on the validation block (lowest validation loss among the grid
epochs), never on the non-members or the test block, and is reported as an extra row.

Variants differ in dropout and weight decay (AdamW, decoupled: each step shrinks the weights by
learning_rate * weight_decay, so values far above 0.05 are needed for a visible effect).

Run from the project root:  python -m experiments.run_d1_sweep --seeds 0 1 2 --workers 4 --threads 1
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src.attacks import ShadowAttack
from src.data import protocol_split
from src.evaluation import evaluate_probs
from src.metrics import cross_entropy_per_example
from src.models import TrainConfig, set_seed, to_tensors, train_mlp

from .common import RunOptions, build_parser, dataset, parse_options, print_summary, run_grid

EPOCH_GRID = (1, 2, 3, 5, 8, 12, 20, 30, 50, 100, 150)
VARIANTS = {
    "plain": {"dropout": 0.0, "weight_decay": 0.0},
    "dropout0.3": {"dropout": 0.3, "weight_decay": 0.0},
    "dropout0.5": {"dropout": 0.5, "weight_decay": 0.0},
    "wd1": {"dropout": 0.0, "weight_decay": 1.0},
    "wd10": {"dropout": 0.0, "weight_decay": 10.0},
    "dropout0.3_wd0.05": {"dropout": 0.3, "weight_decay": 0.05},
}


def snapshot_probabilities(X, y, member_ids, eval_ids, cfg, epochs):
    """Train once and return ``{epoch: {block: class probabilities}}`` for the evaluation blocks."""
    scaler = StandardScaler().fit(X[member_ids])
    X_train, y_train = to_tensors(scaler, X, y, member_ids)
    blocks = {name: to_tensors(scaler, X, y, ids)[0] for name, ids in eval_ids.items()}
    snapshots: dict[int, dict[str, np.ndarray]] = {}

    def record(epoch: int, model: torch.nn.Module) -> None:
        """Save the class probabilities of every evaluation block at this epoch."""
        with torch.no_grad():
            snapshots[epoch] = {name: torch.softmax(model(t), 1).cpu().numpy() for name, t in blocks.items()}

    train_mlp(X_train, y_train, cfg, snapshot_epochs=epochs, on_snapshot=record)
    return snapshots


def compute(name: str, seed: int, opts: RunOptions, epochs: tuple[int, ...] = EPOCH_GRID) -> list[dict]:
    """One variant and seed: a metrics row per epoch of the grid, plus the early-stopping row."""
    X, y, _ = dataset(opts.dataset)
    cfg = TrainConfig(epochs=max(epochs), hidden=opts.hidden, **VARIANTS[name])
    set_seed(seed)
    split = protocol_split(len(X), seed, legacy=opts.legacy_split)

    # Shadow models copy the target's recipe; the member and non-member draws match ShadowAttack.fit.
    rng = np.random.RandomState(seed)
    shadows = []
    for _ in range(opts.n_shadows):
        chosen = rng.choice(split.pool, 6000, replace=False)
        members, nonmembers = chosen[:3000], chosen[3000:]
        probs = snapshot_probabilities(X, y, members, {"members": members, "nonmembers": nonmembers}, cfg, epochs)
        shadows.append((probs, members, nonmembers))
    target = snapshot_probabilities(
        X, y, split.members,
        {"members": split.members, "nonmembers": split.nonmembers, "validation": split.validation, "test": split.test},
        cfg, epochs,
    )

    rows = []
    for epoch in epochs:
        shadow_probs = np.vstack([np.vstack([p[epoch]["members"], p[epoch]["nonmembers"]]) for p, _, _ in shadows])
        shadow_labels = np.concatenate([np.r_[y[m], y[n]] for _, m, n in shadows])
        shadow_membership = np.concatenate([np.r_[np.ones(len(m)), np.zeros(len(n))] for _, m, n in shadows])
        attack = ShadowAttack(n_shadows=opts.n_shadows, seed=seed).fit_from_probs(
            shadow_probs, shadow_labels, shadow_membership
        )
        t = target[epoch]
        metrics = evaluate_probs(
            t["members"], y[split.members], t["nonmembers"], y[split.nonmembers],
            t["test"], y[split.test], attack,
        )
        metrics.pop("_scores")
        validation_loss = float(cross_entropy_per_example(t["validation"], y[split.validation]).mean())
        rows.append({"config": f"{name} e{epoch}", "variant": name, "epoch": epoch, "seed": seed,
                     "val_loss": validation_loss, **metrics})

    # Early stopping: the epoch is picked on validation data only.
    chosen = min(rows, key=lambda row: row["val_loss"])
    rows.append({**chosen, "config": f"{name} early-stop", "selected_epoch": chosen["epoch"]})
    return rows


def main() -> None:
    """Run the epoch sweep for the requested variants and seeds and print the mean results."""
    parser = build_parser(__doc__, "d1_sweep")
    parser.add_argument("--epochs", type=int, nargs="+", default=list(EPOCH_GRID), help="epoch grid")
    args, opts = parse_options(parser)
    run_grid(args.out, args.seeds, args.configs or list(VARIANTS), compute,
             workers=args.workers, threads=args.threads, opts=opts, epochs=tuple(args.epochs))
    print_summary(args.out, "config")


if __name__ == "__main__":
    main()
