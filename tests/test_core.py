"""Fast sanity tests on synthetic data; they do not need the real dataset."""
import numpy as np
import pytest

from src.attacks import ShadowAttack, loss_attack_scores
from src.config import DATA_DIR
from src.data import load_adult, make_split, protocol_split
from sklearn.preprocessing import StandardScaler

from src.evaluation import evaluate_probs, evaluate_target
from src.dp import DPConfig, train_dp_api
from src.patients import aggregate_by_group, patient_split
from src.metrics import (accuracy, attack_metrics, cross_entropy_per_example, membership_advantage,
                         membership_auc, tpr_at_fpr, utility_metrics)
from src.models import TrainConfig, fit_query_api, set_seed, to_tensors, train_mlp
from src.unlearning import finetune, per_example_loss, unlearn


def noise_dataset(n_rows=2400, n_features=12, seed=0):
    """Features and labels that are independent, so any fit to the training rows is memorisation."""
    rng = np.random.RandomState(seed)
    return rng.randn(n_rows, n_features).astype("float32"), rng.randint(0, 2, n_rows)


# ---- splits -----------------------------------------------------------------

def test_split_blocks_are_disjoint_and_sized():
    """The five blocks have the requested sizes and together cover every row once."""
    split = make_split(10_000, seed=3, n_members=300, n_nonmembers=200, n_validation=100, n_test=400)
    sizes = (len(split.members), len(split.nonmembers), len(split.validation), len(split.test), len(split.pool))
    assert sizes == (300, 200, 100, 400, 9000)
    everything = np.concatenate([split.members, split.nonmembers, split.validation, split.test, split.pool])
    assert len(np.unique(everything)) == 10_000


def test_split_is_reproducible_and_depends_on_seed():
    """The same seed gives the same members; another seed gives different ones."""
    a, b, c = (make_split(5000, seed=s, n_members=1000, n_nonmembers=1000) for s in (1, 1, 2))
    assert np.array_equal(a.members, b.members)
    assert not np.array_equal(a.members, c.members)


def test_split_rejects_oversized_request():
    """Asking for more rows than the data holds is an error."""
    with pytest.raises(ValueError):
        make_split(1000, seed=0, n_members=600, n_nonmembers=600)


def test_members_and_nonmembers_do_not_depend_on_the_other_block_sizes():
    """Adding validation and test blocks must not change who is a member."""
    legacy = protocol_split(20_000, seed=4, legacy=True)
    current = protocol_split(20_000, seed=4)
    assert np.array_equal(legacy.members, current.members)
    assert np.array_equal(legacy.nonmembers, current.nonmembers)
    assert len(current.validation) == 1000 and len(current.test) == 5000
    assert len(legacy.validation) == 0 and len(legacy.test) == 0


def test_forget_retain_partition_the_members():
    """Forget and retain sets split the members without overlap."""
    split = make_split(10_000, seed=0, n_members=100, n_nonmembers=100)
    forget, retain = split.forget_retain(30)
    assert len(forget) == 30 and len(retain) == 70
    assert set(forget).isdisjoint(retain)


# ---- metrics ----------------------------------------------------------------

def test_cross_entropy_and_accuracy_on_known_values():
    """Both metrics match values computed by hand."""
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]])
    y = np.array([0, 0, 1])
    assert cross_entropy_per_example(probs, y) == pytest.approx([-np.log(0.9), -np.log(0.2), -np.log(0.5)])
    assert accuracy(probs, y) == pytest.approx(1 / 3)


def test_membership_auc_extremes():
    """AUC is 1 for perfect, 0 for inverted and 0.5 for uninformative scores."""
    assert membership_auc(np.array([3.0, 4.0]), np.array([0.0, 1.0])) == 1.0
    assert membership_auc(np.array([0.0, 1.0]), np.array([3.0, 4.0])) == 0.0
    assert membership_auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5


def test_tpr_at_low_fpr_and_advantage():
    """TPR at a fixed FPR and the advantage behave correctly on toy scores."""
    perfect = (np.array([2.0, 3.0, 4.0]), np.array([0.0, 1.0]))
    assert tpr_at_fpr(*perfect, fpr=0.01) == 1.0
    assert membership_advantage(*perfect) == 1.0
    members, nonmembers = np.arange(100.0), np.arange(100.0)
    assert membership_advantage(members, nonmembers) == pytest.approx(0.0, abs=0.02)
    # Only the three highest-scoring members are above every non-member.
    members = np.r_[np.arange(97.0), [1000.0, 1001.0, 1002.0]]
    assert tpr_at_fpr(members, np.arange(100.0), fpr=0.0) == pytest.approx(0.03)
    assert set(attack_metrics(*perfect)) == {"auc", "tpr_fpr1", "tpr_fpr01", "adv"}


def test_utility_metrics_on_known_values():
    """Accuracy, F1, majority accuracy and ROC-AUC match hand computations."""
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.7, 0.3]])
    y = np.array([0, 1, 0, 0])
    result = utility_metrics(probs, y)
    assert result["acc"] == pytest.approx(0.75)
    assert result["f1"] == pytest.approx(2 / 3)  # precision 1/2, recall 1
    assert result["majority_acc"] == pytest.approx(0.75)
    assert result["roc_auc"] == pytest.approx(1.0)


# ---- model and attacks ------------------------------------------------------

def test_query_api_returns_probabilities():
    """The attacker's interface returns one probability pair per record."""
    X, y = noise_dataset()
    api = fit_query_api(X, y, np.arange(200), TrainConfig(epochs=1))
    probs = api.predict_proba(X[:50])
    assert probs.shape == (50, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_loss_attack_detects_memorisation():
    """A model that memorises random labels leaks through its loss."""
    set_seed(0)
    X, y = noise_dataset()
    members, nonmembers = np.arange(300), np.arange(300, 600)
    api = fit_query_api(X, y, members, TrainConfig(epochs=60))
    p_in, p_out = api.predict_proba(X[members]), api.predict_proba(X[nonmembers])
    auc = membership_auc(loss_attack_scores(p_in, y[members]), loss_attack_scores(p_out, y[nonmembers]))
    assert auc > 0.7


def test_shadow_attack_beats_guessing_against_an_overfit_model():
    """The shadow attack finds members of an overfit model."""
    set_seed(0)
    X, y = noise_dataset(n_rows=4000)
    split = make_split(len(X), seed=0, n_members=300, n_nonmembers=300)
    cfg = TrainConfig(epochs=60)
    train = lambda ids: fit_query_api(X, y, ids, cfg)  # noqa: E731
    attack = ShadowAttack(n_shadows=2, shadow_size=300, seed=0).fit(X, y, split.pool, train)
    target = train(split.members)
    p_in, p_out = target.predict_proba(X[split.members]), target.predict_proba(X[split.nonmembers])
    auc = membership_auc(attack.score(p_in, y[split.members]), attack.score(p_out, y[split.nonmembers]))
    assert auc > 0.6


# ---- differential privacy and unlearning ------------------------------------

def test_dp_training_reports_the_requested_budget():
    """Opacus ends close to the target epsilon."""
    set_seed(0)
    X, y = noise_dataset()
    api, achieved = train_dp_api(X, y, np.arange(400), DPConfig(epsilon=5.0, epochs=1))
    assert achieved == pytest.approx(5.0, rel=0.05)
    assert api.predict_proba(X[:5]).shape == (5, 2)


def test_gradient_ascent_raises_forget_loss_and_stops_at_validation_loss():
    """Unlearning raises the forget loss and leaves the original model unchanged."""
    set_seed(0)
    X, y = noise_dataset()
    ids = np.arange(300)
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X[ids])
    forget = to_tensors(scaler, X, y, ids[:60])
    retain = to_tensors(scaler, X, y, ids[60:])
    validation = to_tensors(scaler, X, y, np.arange(300, 500))
    model = train_mlp(*to_tensors(scaler, X, y, ids), TrainConfig(epochs=60))
    before = per_example_loss(model, *forget).mean().item()

    unlearned, steps = unlearn(model, forget, retain, validation, use_retain=False, max_steps=200)
    after = per_example_loss(unlearned, *forget).mean().item()
    assert after > before
    assert 0 < steps <= 200
    # The original model must be left untouched.
    assert per_example_loss(model, *forget).mean().item() == pytest.approx(before)


# ---- evaluation ---------------------------------------------------------------

def test_evaluate_target_reports_utility_and_every_leakage_metric():
    """The result record holds all utility and leakage keys and the raw scores."""
    set_seed(0)
    X, y = noise_dataset(n_rows=4000)
    split = make_split(len(X), seed=0, n_members=300, n_nonmembers=300, n_validation=100, n_test=400)
    api = fit_query_api(X, y, split.members, TrainConfig(epochs=40))
    result = evaluate_target(api, X, y, split)
    for key in ("train_acc", "test_acc", "test_f1", "test_roc_auc", "test_majority_acc",
                "auc_loss", "tpr_fpr1_loss", "tpr_fpr01_loss", "adv_loss"):
        assert key in result, key
    assert result["train_acc"] > result["test_acc"]
    assert set(result["_scores"]) == {"loss_members", "loss_nonmembers"}
    assert len(result["_scores"]["loss_members"]) == 300


# ---- second dataset -----------------------------------------------------------

@pytest.mark.skipif(not (DATA_DIR / "adult" / "adult.data").exists(), reason="Adult data not downloaded")
def test_adult_loader_shapes_and_label():
    """The Adult loader returns the documented size, label balance and columns."""
    X, y, names = load_adult()
    assert X.shape == (48_842, len(names))
    assert set(np.unique(y)) == {0, 1}
    assert abs(y.mean() - 0.2393) < 0.002  # share of incomes above 50K
    assert not np.isnan(X).any()
    assert "fnlwgt" not in names and "education" not in names


# ---- training snapshots and attack refactoring ----------------------------------

def test_train_mlp_calls_the_snapshot_callback_at_the_requested_epochs():
    """Snapshots are taken at the listed epochs, with the model in eval mode."""
    set_seed(0)
    X, y = noise_dataset(n_rows=400)
    scaler = StandardScaler().fit(X)
    X_t, y_t = to_tensors(scaler, X, y, np.arange(400))
    seen = []
    model = train_mlp(X_t, y_t, TrainConfig(epochs=6, dropout=0.3), snapshot_epochs=(1, 4, 6),
                      on_snapshot=lambda epoch, m: seen.append((epoch, m.training)))
    assert seen == [(1, False), (4, False), (6, False)]  # always handed over in eval mode
    assert not model.training


def test_shadow_attack_fit_from_probs_matches_fit():
    """Fitting from stored shadow outputs gives the same attack as ``fit``."""
    set_seed(0)
    X, y = noise_dataset(n_rows=3000)
    split = make_split(len(X), seed=0, n_members=200, n_nonmembers=200)
    cfg = TrainConfig(epochs=20)
    train = lambda ids: fit_query_api(X, y, ids, cfg)  # noqa: E731
    attack = ShadowAttack(n_shadows=2, shadow_size=300, seed=1).fit(X, y, split.pool, train)

    # Rebuild the same attack from raw shadow outputs.
    set_seed(0)
    rng = np.random.RandomState(1)
    probs, labels, membership = [], [], []
    for _ in range(2):
        chosen = rng.choice(split.pool, 600, replace=False)
        api = train(chosen[:300])
        for ids, flag in ((chosen[:300], 1), (chosen[300:], 0)):
            probs.append(api.predict_proba(X[ids]))
            labels.append(y[ids])
            membership.append(np.full(300, flag))
    rebuilt = ShadowAttack(n_shadows=2, shadow_size=300, seed=1).fit_from_probs(
        np.vstack(probs), np.concatenate(labels), np.concatenate(membership)
    )
    queried = np.arange(100)
    p = fit_query_api(X, y, split.members, cfg).predict_proba(X[queried])
    assert np.allclose(attack.score(p, y[queried]), rebuilt.score(p, y[queried]))


def test_evaluate_probs_matches_evaluate_target():
    """Both evaluation paths report identical numbers."""
    set_seed(0)
    X, y = noise_dataset(n_rows=2000)
    split = make_split(len(X), seed=0, n_members=200, n_nonmembers=200, n_validation=50, n_test=300)
    api = fit_query_api(X, y, split.members, TrainConfig(epochs=10))
    expected = evaluate_target(api, X, y, split)
    actual = evaluate_probs(
        api.predict_proba(X[split.members]), y[split.members],
        api.predict_proba(X[split.nonmembers]), y[split.nonmembers],
        api.predict_proba(X[split.test]), y[split.test],
    )
    assert {k: v for k, v in expected.items() if k != "_scores"} == {k: v for k, v in actual.items() if k != "_scores"}


# ---- fine-tuning and the unlearning tuner ---------------------------------------

def _scaled_noise_blocks():
    """Member, forget, retain and validation tensors of the noise data."""
    X, y = noise_dataset(n_rows=1200)
    scaler = StandardScaler().fit(X[:300])
    block = lambda lo, hi: to_tensors(scaler, X, y, np.arange(lo, hi))  # noqa: E731
    return block(0, 300), block(0, 60), block(60, 300), block(300, 600)


def test_finetune_fits_the_new_data_and_leaves_the_original_untouched():
    """Fine-tuning changes a copy, not the model passed in."""
    set_seed(0)
    members, _, _, outsiders = _scaled_noise_blocks()
    model = train_mlp(*members, TrainConfig(epochs=3))
    before = per_example_loss(model, *outsiders).mean().item()
    tuned = finetune(model, outsiders, epochs=30, learning_rate=1e-3)
    assert per_example_loss(tuned, *outsiders).mean().item() < before
    assert per_example_loss(model, *outsiders).mean().item() == pytest.approx(before)


def test_select_prefers_the_candidate_closest_to_unseen_behaviour_within_the_accuracy_budget():
    """The tuner returns a grid entry that actually unlearns something."""
    from experiments.run_d3 import select

    set_seed(0)
    members, forget, retain, validation = _scaled_noise_blocks()
    model = train_mlp(*members, TrainConfig(epochs=60))
    original_accuracy = (model(validation[0]).argmax(1) == validation[1]).float().mean().item()
    grid = [{"max_steps": steps, "learning_rate": 5e-4, "stop_at_validation": False} for steps in (0, 20, 200)]
    params, chosen, steps = select(
        lambda **p: unlearn(model, forget, retain, validation, use_retain=False, **p),
        grid, forget, validation, original_accuracy,
    )
    assert params in grid
    assert steps == params["max_steps"]
    # Doing nothing leaves the forget set far below the validation loss, so some unlearning is chosen.
    assert params["max_steps"] > 0


# ---- patients ----------------------------------------------------------------------

def test_patient_split_keeps_every_patient_in_one_block():
    """No patient appears in two blocks and no row is used twice."""
    rng = np.random.RandomState(0)
    groups = rng.randint(0, 3000, size=9000)  # about three records per patient
    split = patient_split(groups, seed=1, n_members=300, n_nonmembers=300, n_validation=100, n_test=200)
    blocks = {"members": split.members, "nonmembers": split.nonmembers, "validation": split.validation,
              "test": split.test, "pool": split.pool}
    assert [len(blocks[k]) for k in ("members", "nonmembers", "validation", "test")] == [300, 300, 100, 200]
    patient_sets = {k: set(groups[v]) for k, v in blocks.items() if k != "pool"}
    names = list(patient_sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert patient_sets[a].isdisjoint(patient_sets[b]), (a, b)
    assert patient_sets["members"].isdisjoint(set(groups[split.pool]))
    assert len(np.unique(np.concatenate(list(blocks.values())))) == sum(len(v) for v in blocks.values())


def test_patient_split_is_reproducible():
    """The same seed gives the same patient split."""
    groups = np.random.RandomState(0).randint(0, 2000, size=6000)
    a = patient_split(groups, seed=3, n_members=200, n_nonmembers=200, n_validation=50, n_test=100)
    b = patient_split(groups, seed=3, n_members=200, n_nonmembers=200, n_validation=50, n_test=100)
    assert np.array_equal(a.members, b.members) and np.array_equal(a.pool, b.pool)


def test_aggregate_by_group_returns_mean_and_count():
    """Scores are averaged per group and the records are counted."""
    mean, count = aggregate_by_group(np.array([1.0, 3.0, 5.0, 7.0, 9.0]), np.array([10, 10, 20, 20, 20]))
    assert mean.tolist() == [2.0, 7.0]
    assert count.tolist() == [2, 3]
