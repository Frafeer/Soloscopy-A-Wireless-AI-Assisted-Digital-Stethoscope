"""Tests for models.adaboost_abstain.AdaBoostAbstain.

Run from the repository root (needs ``pip install pytest``)::

    pytest ml/tests/test_adaboost_abstain.py -q
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.ensemble import AdaBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from models.adaboost_abstain import AdaBoostAbstain


def make_data(n: int = 1500, p: int = 20, missing: float = 0.0, seed: int = 0,
              weights: tuple[float, float] = (0.8, 0.2)):
    """Imbalanced synthetic data with values removed completely at random."""
    X, y = make_classification(n_samples=n, n_features=p, n_informative=8,
                               n_redundant=2, weights=list(weights), flip_y=0.02,
                               class_sep=1.0, random_state=seed)
    rng = np.random.default_rng(seed)
    X = X.copy()
    X[rng.random(X.shape) < missing] = np.nan
    return X, y


# --------------------------------------------------------- exact algorithm
def test_first_stump_matches_brute_force_search():
    """With one round, the chosen stump must equal an exhaustive search."""
    rng = np.random.default_rng(1)
    n, p = 80, 6
    X = rng.normal(size=(n, p))
    y = (X[:, 2] + 0.5 * rng.normal(size=n) > 0.3).astype(int)
    X[rng.random(X.shape) < 0.15] = np.nan

    model = AdaBoostAbstain(n_estimators=1).fit(X, y)

    ys = np.where(y == 1, 1.0, -1.0)
    b0 = 0.5 * np.log((ys > 0).sum() / (ys < 0).sum())
    w = np.exp(-ys * b0)
    w /= w.sum()
    best = (np.inf, None, None, None, None)
    for j in range(p):
        values = np.unique(X[~np.isnan(X[:, j]), j])
        for tau in (values[:-1] + values[1:]) / 2:
            h = np.where(np.isnan(X[:, j]), 0.0, np.where(X[:, j] >= tau, 1.0, -1.0))
            d0 = w[h == 0].sum()
            d_plus = w[ys * h > 0].sum()
            d_minus = w[ys * h < 0].sum()
            obj = d0 + 2 * np.sqrt(d_plus * d_minus)
            if obj < best[0]:
                best = (obj, j, tau, d_plus, d_minus)
    _, j, tau, d_plus, d_minus = best
    assert model.stump_features_[0] == j
    assert model.stump_thresholds_[0] == pytest.approx(tau)
    assert model.stump_alphas_[0] == pytest.approx(
        0.5 * np.log((d_plus + 1e-10) / (d_minus + 1e-10)))
    assert model.bias_ == pytest.approx(b0)


def test_separable_single_feature_is_learned_perfectly():
    """Checks that separable single feature is learned perfectly."""
    x = np.concatenate([np.linspace(0, 1, 50), np.linspace(2, 3, 50)])
    y = np.array([0] * 50 + [1] * 50)
    model = AdaBoostAbstain(n_estimators=5).fit(x[:, None], y)
    assert model.stump_thresholds_[0] == pytest.approx(1.5, abs=0.05)
    assert (model.predict(x[:, None]) == y).all()
    assert model.stump_alphas_[0] > 1.0


def test_exponential_loss_never_increases():
    """Checks that exponential loss never increases."""
    X, y = make_data(missing=0.2)
    model = AdaBoostAbstain(n_estimators=60).fit(X, y)
    assert np.all(np.diff(model.loss_history_) <= 1e-9)
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_tol_stops_early_and_default_runs_all_rounds():
    """Checks that tol stops early and default runs all rounds."""
    X, y = make_data()
    full = AdaBoostAbstain(n_estimators=60).fit(X, y)
    early = AdaBoostAbstain(n_estimators=60, tol=0.05).fit(X, y)
    assert full.n_estimators_ == 60
    assert 1 <= early.n_estimators_ < 60


# ------------------------------------------------------------------ abstain
def test_missing_values_make_stumps_abstain():
    """Checks that missing values make stumps abstain."""
    X, y = make_data(missing=0.1)
    model = AdaBoostAbstain(n_estimators=30).fit(X, y)
    row = np.full((1, X.shape[1]), np.nan)
    assert model.decision_function(row)[0] == pytest.approx(model.bias_)

    # score computed by hand from the stumps, for rows with missing values
    sample = X[:25]
    expected = []
    for x in sample:
        total = model.bias_
        for j, t, a in zip(model.stump_features_, model.stump_thresholds_,
                           model.stump_alphas_):
            if not np.isnan(x[j]):
                total += a if x[j] >= t else -a
        expected.append(total)
    assert model.decision_function(sample) == pytest.approx(expected)


def test_unused_features_do_not_change_predictions():
    """Checks that unused features do not change predictions."""
    X, y = make_data()
    model = AdaBoostAbstain(n_estimators=10).fit(X, y)
    unused = np.setdiff1d(np.arange(X.shape[1]), model.stump_features_)
    X2 = X.copy()
    X2[:, unused] = np.nan
    assert model.decision_function(X2) == pytest.approx(model.decision_function(X))


# ---------------------------------------------------------------- the bias
def test_uninformative_features_predict_the_majority_class():
    """Checks that uninformative features predict the majority class."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(600, 5))
    y = (rng.random(600) < 0.1).astype(int)           # 10% positives, unrelated to X
    model = AdaBoostAbstain(n_estimators=3).fit(X, y)
    assert model.bias_ < 0                              # prevalence-aware bias
    assert (model.predict(X) == 0).mean() > 0.9


# ----------------------------------------------------------------- the API
def test_labels_can_be_any_two_values():
    """Checks that labels can be any two values."""
    X, y = make_data(n=400)
    a = AdaBoostAbstain(n_estimators=20).fit(X, y)
    b = AdaBoostAbstain(n_estimators=20).fit(X, np.where(y == 1, 7, -3))
    c = AdaBoostAbstain(n_estimators=20).fit(X, np.where(y == 1, "abn", "nor"))
    assert (b.predict(X) == np.where(a.predict(X) == 1, 7, -3)).all()
    assert (c.predict(X) == np.where(a.predict(X) == 1, "abn", "nor")).all()


def test_predict_proba_is_valid_and_consistent_with_predict():
    """Checks that predict proba is valid and consistent with predict."""
    X, y = make_data(missing=0.1)
    model = AdaBoostAbstain(n_estimators=25).fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert ((proba[:, 1] > 0.5) == (model.predict(X) == 1)).all()


def test_sample_weight_uniform_equals_none_and_zero_weight_ignores_rows():
    """Checks that sample weight uniform equals none and zero weight ignores rows."""
    X, y = make_data(n=500)
    base = AdaBoostAbstain(n_estimators=15).fit(X, y)
    same = AdaBoostAbstain(n_estimators=15).fit(X, y, sample_weight=np.full(len(y), 3.0))
    assert base.decision_function(X) == pytest.approx(same.decision_function(X))

    weights = np.ones(len(y))
    weights[:100] = 0.0
    dropped = AdaBoostAbstain(n_estimators=15).fit(X, y, sample_weight=weights)
    only = AdaBoostAbstain(n_estimators=15).fit(X[100:], y[100:])
    assert dropped.decision_function(X) == pytest.approx(only.decision_function(X))


def test_sklearn_compatibility_clone_pipeline_and_cross_validation():
    """Checks that sklearn compatibility clone pipeline and cross validation."""
    X, y = make_data(n=600, missing=0.2)
    model = AdaBoostAbstain(n_estimators=20, tol=1e-4)
    assert clone(model).get_params() == model.get_params()
    scores = cross_val_score(model, X, y, cv=3, scoring="roc_auc")
    assert scores.mean() > 0.8
    pipe = make_pipeline(AdaBoostAbstain(n_estimators=10))
    assert pipe.fit(X, y).predict(X).shape == y.shape


def test_export_roundtrip_predicts_identically():
    """Checks that export roundtrip predicts identically."""
    X, y = make_data(missing=0.1)
    model = AdaBoostAbstain(n_estimators=30).fit(X, y)
    rebuilt = AdaBoostAbstain.from_dict(model.to_dict())
    assert rebuilt.decision_function(X) == pytest.approx(model.decision_function(X))
    assert (rebuilt.predict(X) == model.predict(X)).all()


def test_feature_importances_sum_to_one_and_favor_informative_features():
    """Checks that feature importances sum to one and favor informative features."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(800, 10))
    y = (X[:, 4] > 0).astype(int)
    model = AdaBoostAbstain(n_estimators=20).fit(X, y)
    assert model.feature_importances_.sum() == pytest.approx(1.0)
    assert int(np.argmax(model.feature_importances_)) == 4


def test_bad_inputs_raise_clear_errors():
    """Checks that bad inputs raise clear errors."""
    X, y = make_data(n=100)
    with pytest.raises(ValueError):
        AdaBoostAbstain().fit(X, np.zeros(len(y)))             # one class
    with pytest.raises(ValueError):
        AdaBoostAbstain().fit(X[:, 0], y)                       # 1-D X
    Xinf = X.copy()
    Xinf[0, 0] = np.inf
    with pytest.raises(ValueError):
        AdaBoostAbstain().fit(Xinf, y)
    model = AdaBoostAbstain(n_estimators=3).fit(X, y)
    with pytest.raises(ValueError):
        model.decision_function(X[:, :5])                       # wrong width
    with pytest.raises(Exception):
        AdaBoostAbstain().predict(X)                            # not fitted


# --------------------------------------------- comparison with scikit-learn
def _sklearn_boost():
    """scikit-learn's AdaBoost with stumps (the 'algorithm' option was removed
    in recent scikit-learn versions, where SAMME is the only choice)."""
    stump = DecisionTreeClassifier(max_depth=1)
    try:
        return AdaBoostClassifier(stump, n_estimators=100, algorithm="SAMME",
                                  random_state=0)
    except TypeError:
        return AdaBoostClassifier(stump, n_estimators=100, random_state=0)


def _scores(model, X_tr, y_tr, X_te, y_te, proba):
    """Helper: scores."""
    model.fit(X_tr, y_tr)
    return (roc_auc_score(y_te, proba(model, X_te)),
            balanced_accuracy_score(y_te, model.predict(X_te)))


def test_matches_sklearn_adaboost_when_nothing_is_missing():
    """Checks that matches sklearn adaboost when nothing is missing."""
    X, y = make_data(n=2000, p=25, missing=0.0, seed=11)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
    ours = _scores(AdaBoostAbstain(n_estimators=100), X_tr, y_tr, X_te, y_te,
                   lambda m, X: m.decision_function(X))
    theirs = _scores(_sklearn_boost(), X_tr, y_tr, X_te, y_te,
                     lambda m, X: m.decision_function(X))
    assert ours[0] > theirs[0] - 0.03                  # AUC comparable
    # ours balances the classes through the bias; sklearn does not
    assert ours[1] > theirs[1] - 0.03


@pytest.mark.parametrize("missing", [0.2, 0.4])
def test_not_worse_than_mean_imputation_when_values_are_missing(missing):
    """Checks that not worse than mean imputation when values are missing."""
    X, y = make_data(n=2000, p=25, missing=missing, seed=21)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
    ours = _scores(AdaBoostAbstain(n_estimators=100), X_tr, y_tr, X_te, y_te,
                   lambda m, X: m.decision_function(X))
    imputed = make_pipeline(SimpleImputer(strategy="mean"), _sklearn_boost())
    theirs = _scores(imputed, X_tr, y_tr, X_te, y_te,
                     lambda m, X: m.decision_function(X))
    assert ours[0] > theirs[0] - 0.03
