"""D2: DP-SGD at several privacy budgets and training settings against both attacks.

The normalisation statistics (mean and variance of every feature) are computed from public data,
the first ``PUBLIC_SCALER_ROWS`` records of the attacker's pool, instead of from the members, so
that the differential-privacy guarantee covers the whole training pipeline. ``--legacy-split``
uses statistics from the members instead for the baseline check.

The default configurations are the epsilon grid. The sensitivity configurations vary the clipping
norm and the number of epochs at epsilon = 10; run them by name with ``--configs``.

Run from the project root:  python -m experiments.run_d2 --seeds 0 1 2 [--workers 4]
(on a machine with a GPU, use the CUDA environment: DP-SGD is about 4x faster there)
"""
from __future__ import annotations

from dataclasses import replace

from src.attacks import ShadowAttack
from src.data import protocol_split
from src.dp import DPConfig, train_dp_api
from src.evaluation import evaluate_target
from src.models import set_seed

from .common import RunOptions, build_parser, dataset, parse_options, print_summary, run_grid

PUBLIC_SCALER_ROWS = 2000
EPSILONS = (0.5, 1, 2, 3, 5, 10, 20, 50)
CONFIGS = {f"D2_eps{eps}": DPConfig(epsilon=eps) for eps in EPSILONS}
SENSITIVITY = {
    "D2_eps10_clip0.3": DPConfig(epsilon=10, max_grad_norm=0.3),
    "D2_eps10_clip3": DPConfig(epsilon=10, max_grad_norm=3.0),
    "D2_eps10_ep5": DPConfig(epsilon=10, epochs=5),
    "D2_eps10_ep50": DPConfig(epsilon=10, epochs=50),
}
ALL_CONFIGS = {**CONFIGS, **SENSITIVITY}


def compute(name: str, seed: int, opts: RunOptions) -> dict:
    """Attack one DP-SGD model: train its shadow models and the target with the same privacy settings."""
    X, y, _ = dataset(opts.dataset)
    cfg = replace(ALL_CONFIGS[name], hidden=opts.hidden)
    set_seed(seed)
    split = protocol_split(len(X), seed, legacy=opts.legacy_split)
    scaler_ids = None if opts.legacy_split else split.pool[:PUBLIC_SCALER_ROWS]
    # Shadow models are trained with the same DP recipe and budget as the target.
    shadow = ShadowAttack(n_shadows=opts.n_shadows, seed=seed).fit(
        X, y, split.pool, lambda ids: train_dp_api(X, y, ids, cfg, scaler_ids=scaler_ids)[0]
    )
    target, achieved_epsilon = train_dp_api(X, y, split.members, cfg, scaler_ids=scaler_ids)
    return {
        "config": name,
        "seed": seed,
        "achieved_epsilon": achieved_epsilon,
        "scaler": "members" if scaler_ids is None else "public",
        **evaluate_target(target, X, y, split, shadow),
    }


def main() -> None:
    """Check the configuration names, run the grid and print the mean results."""
    args, opts = parse_options(build_parser(__doc__, "d2"))
    unknown = set(args.configs or ()) - set(ALL_CONFIGS)
    if unknown:
        raise SystemExit(f"unknown configurations: {sorted(unknown)}; choose from {sorted(ALL_CONFIGS)}")
    run_grid(args.out, args.seeds, args.configs or list(CONFIGS), compute,
             workers=args.workers, threads=args.threads, opts=opts)
    print_summary(args.out, "config")


if __name__ == "__main__":
    main()
