"""D0 (undefended) and D1 (early stopping, dropout, weight decay) against both attacks.

The extra configuration ``D0_single_attack`` trains the undefended model but attacks it with one
shadow-attack classifier for all records instead of one per true class (an ablation of the attack).

Run from the project root:  python -m experiments.run_d1 --seeds 0 1 2 [--workers 4]
"""
from __future__ import annotations

from dataclasses import replace

from src.attacks import ShadowAttack
from src.data import protocol_split
from src.evaluation import evaluate_target
from src.models import TrainConfig, fit_query_api, set_seed

from .common import RunOptions, build_parser, dataset, parse_options, print_summary, run_grid

CONFIGS = {
    "D0": TrainConfig(epochs=150),
    "D1a": TrainConfig(epochs=5),
    "D1b": TrainConfig(epochs=20),
    "D1c": TrainConfig(epochs=150, dropout=0.3, weight_decay=0.05),
    "D1d": TrainConfig(epochs=20, dropout=0.3, weight_decay=0.05),
}


SINGLE_ATTACK_CONFIG = "D0_single_attack"


def compute(name: str, seed: int, opts: RunOptions) -> dict:
    """Train the shadow models and the target for one configuration and seed, then attack the target."""
    X, y, _ = dataset(opts.dataset)
    per_class = name != SINGLE_ATTACK_CONFIG
    cfg = replace(CONFIGS["D0" if not per_class else name], hidden=opts.hidden)
    set_seed(seed)
    split = protocol_split(len(X), seed, legacy=opts.legacy_split)
    # The attacker's look-alike models copy the target's training recipe.
    shadow = ShadowAttack(n_shadows=opts.n_shadows, per_class=per_class, seed=seed).fit(
        X, y, split.pool, lambda ids: fit_query_api(X, y, ids, cfg)
    )
    target = fit_query_api(X, y, split.members, cfg)
    return {"config": name, "seed": seed, **evaluate_target(target, X, y, split, shadow)}


def main() -> None:
    """Run the requested configurations and seeds and print the mean results."""
    args, opts = parse_options(build_parser(__doc__, "d1"))
    run_grid(args.out, args.seeds, args.configs or [*CONFIGS], compute,
             workers=args.workers, threads=args.threads, opts=opts)
    print_summary(args.out, "config")


if __name__ == "__main__":
    main()
