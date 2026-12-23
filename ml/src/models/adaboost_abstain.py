"""AdaBoost with abstaining decision stumps, as used by Potes et al. (2016).

Implements the "Abstain-Boost" algorithm of Conroy et al., "A dynamic ensemble
approach to robust classification in the presence of missing data", Machine
Learning 102:443-463 (2016), section 3.1. Potes et al. used it as their
feature-based classifier.

The model is ``H(x) = b + sum_t alpha_t * h_t(x)`` where each ``h_t`` is a
decision stump on ONE feature::

    h(x) = +1  if x_j >= tau
           -1  if x_j <  tau
            0  if x_j is missing (NaN)      <- the stump abstains

Missing values are therefore never imputed: a stump whose feature is missing
simply does not vote. The final decision is ``sign(H(x))``.

Training (per boosting round, with sample weights ``w_i ~ exp(-y_i * H(x_i))``):

  1. Re-tune the bias ``b`` so that positive and negative samples carry equal
     total weight (paper eqs. 13-15). This removes the class-prevalence effect
     from the choice of stump while ``b`` itself absorbs the prevalence.
  2. Pick the stump (feature, threshold) minimizing ``D0 + 2*sqrt(D+ * D-)``
     (eq. 7), where D0, D+, D- are the weights of the samples on which the
     stump abstains, is right, and is wrong.
  3. Give it the weight ``alpha = 0.5 * log(D+ / D-)`` (eq. 11).

Choices the paper does not fix (assumptions made here):
  * Thresholds are the midpoints between consecutive distinct feature values.
    Orientation is fixed (+1 above the threshold); a stump that is right on
    the other side simply gets a negative alpha, which is equivalent.
  * ``alpha`` uses a tiny smoothing term ``eps`` so a perfect stump does not
    give an infinite weight.
  * Stopping: at most ``n_estimators`` rounds. Optionally stop when the
    relative decrease of the exponential loss falls below ``tol`` (the paper
    uses 1e-4). Default is off, because Potes et al. tuned the number of
    rounds; their released model uses 100.
  * ``predict_proba`` is ``sigmoid(probability_scale * H)``. The released
    Potes code uses a scale of 1; boosting theory suggests 2.
  * Ties: ``H(x) == 0`` is assigned to the negative class; equal-objective
    stumps resolve to the first feature / lowest threshold.
  * Features need no scaling: stumps only compare values with a threshold.
  * Class imbalance is handled by the bias re-tuning of step 1; there is no
    resampling.

Labels may be any two values. The larger one (as sorted by numpy) is the
positive class, so with 0/1 labels, 1 is positive.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

__all__ = ["AdaBoostAbstain"]


def _best_stump(order: np.ndarray, split_ok: np.ndarray, n_valid: np.ndarray,
                pos: np.ndarray, neg: np.ndarray, w: np.ndarray
                ) -> Optional[tuple[int, int, float, float]]:
    """Finds the stump minimizing ``D0 + 2*sqrt(D+ * D-)`` over all features.

    Args:
        order: ``(n, p)`` indices that sort each column (NaN last).
        split_ok: ``(n-1, p)`` True where a threshold may sit between sorted
            positions ``k`` and ``k+1`` (two distinct, non-missing values).
        n_valid: ``(p,)`` number of non-missing values per feature.
        pos: ``(n,)`` 1.0 where the label is positive, else 0.0.
        neg: ``(n,)`` 1.0 where the label is negative, else 0.0.
        w: ``(n,)`` sample weights summing to 1.

    Returns:
        ``(k, j, d_plus, d_minus)``: the split position ``k`` (between sorted
        positions k and k+1), the feature ``j``, and the weights of correct
        and incorrect votes; or None if no split exists.
    """
    n, p = order.shape
    cum_pos = np.cumsum((w * pos)[order], axis=0)
    cum_neg = np.cumsum((w * neg)[order], axis=0)
    last = np.clip(n_valid - 1, 0, None)
    cols = np.arange(p)
    pos_valid = np.where(n_valid > 0, cum_pos[last, cols], 0.0)
    neg_valid = np.where(n_valid > 0, cum_neg[last, cols], 0.0)

    d_abstain = w.sum() - (pos_valid + neg_valid)               # (p,)
    low_pos, low_neg = cum_pos[:-1], cum_neg[:-1]               # below the split
    d_plus = np.clip(low_neg + (pos_valid - low_pos), 0.0, None)    # h=-1,y=-1 or h=+1,y=+1
    d_minus = np.clip(low_pos + (neg_valid - low_neg), 0.0, None)   # wrong votes
    objective = d_abstain[None, :] + 2.0 * np.sqrt(d_plus * d_minus)
    objective = np.where(split_ok, objective, np.inf)

    k, j = divmod(int(np.argmin(objective)), p)
    if not np.isfinite(objective[k, j]):
        return None
    return k, j, float(d_plus[k, j]), float(d_minus[k, j])


class AdaBoostAbstain(ClassifierMixin, BaseEstimator):
    """AdaBoost classifier whose decision stumps abstain on missing values.

    Args:
        n_estimators: Maximum number of boosting rounds (one stump per round).
        tol: If not None, stop when the relative decrease of the exponential
            loss between two rounds is below this value (the paper uses 1e-4).
        eps: Smoothing added to D+ and D- inside ``alpha = 0.5*log(D+/D-)``.
        probability_scale: ``predict_proba`` returns ``sigmoid(scale * H(x))``.

    Attributes:
        classes_: The two class labels; ``classes_[1]`` is the positive class.
        bias_: The learned bias ``b``.
        stump_features_: Feature index of each stump.
        stump_thresholds_: Threshold of each stump.
        stump_alphas_: Weight of each stump.
        loss_history_: Exponential loss after each round.
        feature_importances_: Share of total ``|alpha|`` carried by each
            feature (sums to 1; all zeros if no stump was learned).
        n_features_in_: Number of features seen in ``fit``.
        n_estimators_: Number of stumps actually learned.
    """

    def __init__(self, n_estimators: int = 100, tol: Optional[float] = None,
                 eps: float = 1e-10, probability_scale: float = 1.0) -> None:
        """Stores the settings (scikit-learn style: nothing is computed until ``fit``).

        Args:
            n_estimators: Number of boosting rounds (stumps).
            tol: Stop early when the weighted error is below this; ``None`` runs all rounds.
            eps: Small number that keeps the logarithms finite.
            probability_scale: Multiplies the decision function before the sigmoid.
        """
        self.n_estimators = n_estimators
        self.tol = tol
        self.eps = eps
        self.probability_scale = probability_scale

    # --------------------------------------------------------- validation
    @staticmethod
    def _as_float_matrix(X: ArrayLike) -> np.ndarray:
        """Converts input to a 2-D float array, allowing NaN but not inf."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        if np.isinf(X).any():
            raise ValueError("X contains infinity. NaN is allowed and means 'missing'.")
        return X

    def __sklearn_tags__(self):  # scikit-learn >= 1.6
        """Tells scikit-learn >= 1.6 that this estimator accepts NaN in the input."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def _more_tags(self) -> dict[str, Any]:  # scikit-learn < 1.6
        """Tells scikit-learn < 1.6 that this estimator accepts NaN in the input."""
        return {"allow_nan": True}

    # ---------------------------------------------------------------- fit
    def fit(self, X: ArrayLike, y: ArrayLike,
            sample_weight: Optional[ArrayLike] = None) -> "AdaBoostAbstain":
        """Learns the stumps and the bias.

        Args:
            X: ``(n_samples, n_features)`` array; NaN marks a missing value.
            y: ``(n_samples,)`` labels with exactly two distinct values.
            sample_weight: Optional per-sample weights (default: all equal).

        Returns:
            The fitted estimator.

        Raises:
            ValueError: If shapes disagree, X contains inf, or y does not
                contain exactly two classes.
        """
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X = self._as_float_matrix(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1-D with one label per row of X")
        classes, y_index = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError(f"Exactly two classes are required, got {len(classes)}")
        n, p = X.shape
        ys = np.where(y_index == 1, 1.0, -1.0)
        pos, neg = (ys > 0).astype(float), (ys < 0).astype(float)

        if sample_weight is None:
            sw = np.ones(n)
        else:
            sw = np.asarray(sample_weight, dtype=float)
            if sw.shape != (n,) or (sw < 0).any() or sw.sum() <= 0:
                raise ValueError("sample_weight must be non-negative with one value per sample")

        # Rows with zero weight must have no influence at all, including on the
        # candidate thresholds, so they are removed.
        keep = sw > 0
        if not keep.all():
            X, ys, sw = X[keep], ys[keep], sw[keep]
            pos, neg = pos[keep], neg[keep]
            n = len(X)

        # Sort every column once (NaN goes last) and find the legal thresholds.
        order = np.argsort(X, axis=0, kind="stable")
        sorted_X = np.take_along_axis(X, order, axis=0)
        n_valid = (~np.isnan(X)).sum(axis=0)
        with np.errstate(invalid="ignore"):
            split_ok = sorted_X[1:] > sorted_X[:-1]          # False when NaN is involved
        thresholds = (sorted_X[:-1] + sorted_X[1:]) / 2.0

        bias = 0.0
        score = np.zeros(n)                                   # H(x_i) so far
        features: list[int] = []
        cuts: list[float] = []
        alphas: list[float] = []
        losses: list[float] = []

        for _ in range(int(self.n_estimators)):
            w = self._weights(sw, ys, score)

            # 1. re-tune the bias so both classes carry equal weight (eqs. 13-15)
            w_pos, w_neg = float((w * pos).sum()), float((w * neg).sum())
            if w_pos <= 0 or w_neg <= 0:
                break
            delta = 0.5 * np.log(w_pos / w_neg)
            bias += delta
            score += delta
            w = self._weights(sw, ys, score)

            # 2. choose the best stump (eq. 7)
            found = _best_stump(order, split_ok, n_valid, pos, neg, w)
            if found is None:
                break
            k, j, d_plus, d_minus = found
            threshold = float(thresholds[k, j])

            # 3. its weight (eq. 11), then update the scores
            alpha = 0.5 * np.log((d_plus + self.eps) / (d_minus + self.eps))
            vote = self._votes(X[:, j], threshold)
            score += alpha * vote
            features.append(j)
            cuts.append(threshold)
            alphas.append(float(alpha))

            loss = float(np.average(np.exp(-ys * score), weights=sw))
            losses.append(loss)
            if (self.tol is not None and len(losses) > 1
                    and (losses[-2] - loss) / losses[-2] < self.tol):
                break

        self.classes_ = classes
        self.bias_ = float(bias)
        self.stump_features_ = np.asarray(features, dtype=int)
        self.stump_thresholds_ = np.asarray(cuts, dtype=float)
        self.stump_alphas_ = np.asarray(alphas, dtype=float)
        self.loss_history_ = np.asarray(losses, dtype=float)
        self.n_features_in_ = p
        self.n_estimators_ = len(features)

        importance = np.bincount(self.stump_features_, weights=np.abs(self.stump_alphas_),
                                 minlength=p)
        total = importance.sum()
        self.feature_importances_ = importance / total if total > 0 else importance
        return self

    @staticmethod
    def _weights(sw: np.ndarray, ys: np.ndarray, score: np.ndarray) -> np.ndarray:
        """Normalized sample weights ``sw_i * exp(-y_i * H(x_i))``."""
        exponent = -ys * score
        w = sw * np.exp(exponent - exponent.max())
        return w / w.sum()

    @staticmethod
    def _votes(x: np.ndarray, threshold: float) -> np.ndarray:
        """Stump output: +1 at or above the threshold, -1 below, 0 if missing."""
        return np.where(np.isnan(x), 0.0, np.where(x >= threshold, 1.0, -1.0))

    # ------------------------------------------------------------ predict
    def decision_function(self, X: ArrayLike) -> np.ndarray:
        """Computes ``H(x) = b + sum_t alpha_t * h_t(x)``.

        Args:
            X: ``(n_samples, n_features)`` array; NaN marks a missing value.

        Returns:
            ``(n_samples,)`` scores. Positive means the positive class.

        Raises:
            ValueError: If the number of features differs from ``fit``.
        """
        check_is_fitted(self, "stump_alphas_")
        X = self._as_float_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        if self.n_estimators_ == 0:
            return np.full(len(X), self.bias_)
        chosen = X[:, self.stump_features_]
        votes = np.where(np.isnan(chosen), 0.0,
                         np.where(chosen >= self.stump_thresholds_, 1.0, -1.0))
        return self.bias_ + votes @ self.stump_alphas_

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Returns ``sigmoid(probability_scale * H(x))`` for both classes.

        Args:
            X: ``(n_samples, n_features)`` array; NaN marks a missing value.

        Returns:
            ``(n_samples, 2)`` probabilities in the order of ``classes_``.
        """
        z = self.probability_scale * self.decision_function(X)
        p_pos = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        return np.column_stack([1.0 - p_pos, p_pos])

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predicts ``classes_[1]`` where ``H(x) > 0``, else ``classes_[0]``.

        Args:
            X: ``(n_samples, n_features)`` array; NaN marks a missing value.

        Returns:
            ``(n_samples,)`` predicted labels.
        """
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

    # ------------------------------------------------------------- export
    def to_dict(self) -> dict[str, Any]:
        """Exports the model as plain Python types (e.g. for JSON / the app).

        To score a sample in another language: start from ``bias``; for each
        stump add ``alpha`` if the feature is >= ``threshold``, subtract it if
        below, and add nothing if the feature is missing. The probability is
        ``sigmoid(probability_scale * total)``.

        Returns:
            A JSON-serialisable dictionary.
        """
        check_is_fitted(self, "stump_alphas_")
        return {
            "bias": self.bias_,
            "probability_scale": float(self.probability_scale),
            "classes": [c.item() if hasattr(c, "item") else c for c in self.classes_],
            "n_features": int(self.n_features_in_),
            "stumps": [{"feature": int(f), "threshold": float(t), "alpha": float(a)}
                       for f, t, a in zip(self.stump_features_, self.stump_thresholds_,
                                          self.stump_alphas_)],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdaBoostAbstain":
        """Rebuilds a fitted model from ``to_dict`` output.

        Args:
            data: Dictionary produced by ``to_dict``.

        Returns:
            A fitted ``AdaBoostAbstain`` that predicts identically.
        """
        model = cls(probability_scale=data["probability_scale"])
        stumps = data["stumps"]
        model.classes_ = np.asarray(data["classes"])
        model.bias_ = float(data["bias"])
        model.stump_features_ = np.asarray([s["feature"] for s in stumps], dtype=int)
        model.stump_thresholds_ = np.asarray([s["threshold"] for s in stumps], dtype=float)
        model.stump_alphas_ = np.asarray([s["alpha"] for s in stumps], dtype=float)
        model.loss_history_ = np.asarray([], dtype=float)
        model.n_features_in_ = int(data["n_features"])
        model.n_estimators_ = len(stumps)
        importance = np.bincount(model.stump_features_, weights=np.abs(model.stump_alphas_),
                                 minlength=model.n_features_in_)
        model.feature_importances_ = (importance / importance.sum()
                                      if importance.sum() > 0 else importance)
        return model
