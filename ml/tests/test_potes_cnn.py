"""Tests for models.potes_cnn (skipped automatically where Keras is missing).

Run from the repository root, e.g. in Colab after ``pip install -e ml pytest``::

    pytest ml/tests/test_potes_cnn.py -q
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("keras")

from models.potes_cnn import (CYCLE_LENGTH, N_BANDS, CycleBatches,  # noqa: E402
                              build_potes_cnn, make_sample_weights, predict_cycles,
                              train_model)
import keras  # noqa: E402


def synthetic_cycles(n: int = 600, seed: int = 0, positive_rate: float = 0.3):
    """Cycles where abnormal ones carry extra energy in band 2 (index 1)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < positive_rate).astype(int)
    x = rng.normal(0, 1, size=(n, N_BANDS, CYCLE_LENGTH)).astype(np.float16)
    burst = np.sin(2 * np.pi * np.arange(600) / 20.0)
    x[y == 1, 1, 300:900] += 3 * burst
    return x, y


# ------------------------------------------------------------- architecture
def test_parameter_count_and_flatten_size_match_the_paper_design():
    """Checks that parameter count and flatten size match the paper design."""
    model = build_potes_cnn()
    assert model.count_params() == 199_929
    assert model.get_layer("concat").output.shape[-1] == 4 * 622 * 4 == 9952
    assert model.input_shape == (None, N_BANDS, CYCLE_LENGTH)
    assert model.output_shape == (None, 1)


def test_each_branch_reads_only_its_own_band():
    """Checks that each branch reads only its own band."""
    model = build_potes_cnn()
    x = np.random.default_rng(1).normal(size=(3, N_BANDS, CYCLE_LENGTH)).astype("float32")
    for band in range(N_BANDS):
        selector = keras.Model(model.input, model.get_layer(f"band{band + 1}_select").output)
        assert np.allclose(selector.predict(x, verbose=0)[:, 0, :], x[:, band, :])


def test_layer_settings_follow_the_paper():
    """Checks that layer settings follow the paper."""
    model = build_potes_cnn()
    c1, c2 = model.get_layer("band1_conv1"), model.get_layer("band1_conv2")
    assert (c1.filters, c1.kernel_size) == (8, (5,))
    assert (c2.filters, c2.kernel_size) == (4, (5,))
    assert model.get_layer("band1_pool1").pool_size == (2,)
    assert model.get_layer("band1_dropout").rate == 0.25
    assert model.get_layer("hidden").units == 20
    assert model.get_layer("hidden_dropout").rate == 0.5
    assert model.get_layer("abnormal_probability").activation.__name__ == "sigmoid"


# ------------------------------------------------------------------ weights
def test_class_weights_balance_the_classes_and_keep_mean_one():
    """Checks that class weights balance the classes and keep mean one."""
    y = np.array([0] * 90 + [1] * 10)
    w = make_sample_weights(y, mode="class")
    assert w.mean() == pytest.approx(1.0)
    assert w[y == 0].sum() == pytest.approx(w[y == 1].sum())
    assert w[y == 1][0] == pytest.approx(5.0)       # 100 / (2 * 10)


def test_recording_weights_give_each_recording_equal_weight_inside_its_class():
    """Checks that recording weights give each recording equal weight inside its class."""
    y = np.array([0] * 30 + [1] * 10)
    ids = np.array(["a"] * 20 + ["b"] * 10 + ["c"] * 10)    # a: 20 cycles, b: 10, c: 10
    w = make_sample_weights(y, ids, "class_recording")
    assert w.mean() == pytest.approx(1.0)
    assert w[y == 0].sum() == pytest.approx(w[y == 1].sum())
    assert w[ids == "a"].sum() == pytest.approx(w[ids == "b"].sum())


def test_weights_reject_bad_inputs():
    """Checks that weights reject bad inputs."""
    with pytest.raises(ValueError):
        make_sample_weights([0, 1], mode="bogus")
    with pytest.raises(ValueError):
        make_sample_weights([0, 1, 0], mode="class_recording")      # no ids
    with pytest.raises(ValueError):
        make_sample_weights([0, 0, 0], mode="class")                # one class
    assert (make_sample_weights([0, 1, 0], mode="none") == 1).all()


# ------------------------------------------------------------------ batches
def test_batches_cover_every_cycle_once_per_epoch_and_convert_to_float32():
    """Checks that batches cover every cycle once per epoch and convert to float32."""
    x, y = synthetic_cycles(n=250)
    seq = CycleBatches(x, y, batch_size=100, shuffle=True, seed=3)
    assert len(seq) == 3
    seen = []
    for i in range(len(seq)):
        xb, yb = seq[i]
        assert xb.dtype == np.float32 and xb.shape[1:] == (N_BANDS, CYCLE_LENGTH)
        seen.append(yb.sum())
    assert sum(seen) == y.sum()


# ----------------------------------------------------------------- training
def test_training_learns_a_simple_task_and_early_stopping_restores_best():
    """Checks that training learns a simple task and early stopping restores best."""
    x, y = synthetic_cycles(n=900, seed=2)
    x_tr, y_tr, x_va, y_va = x[:650], y[:650], x[650:], y[650:]
    model, history = train_model(x_tr, y_tr, x_va, y_va, batch_size=128, max_epochs=40,
                                 patience=4, verbose=0)
    probs = predict_cycles(model, x_va, batch_size=128)
    assert probs.shape == (len(y_va),) and (0 <= probs).all() and (probs <= 1).all()
    pos, neg = probs[y_va == 1], probs[y_va == 0]
    auc = (pos[:, None] > neg[None, :]).mean()
    assert auc > 0.95
    assert len(history.history["val_loss"]) <= 40
    # the restored weights reproduce (about) the best validation loss seen
    best = min(history.history["val_loss"])
    final = model.evaluate(CycleBatches(x_va, y_va, batch_size=128), verbose=0)[0]
    assert final == pytest.approx(best, rel=0.2)


def test_training_is_reproducible_with_the_same_seed():
    """Checks that training is reproducible with the same seed."""
    x, y = synthetic_cycles(n=300, seed=4)
    runs = [train_model(x[:200], y[:200], x[200:], y[200:], batch_size=64, max_epochs=2,
                        verbose=0, seed=7)[1].history["loss"] for _ in range(2)]
    assert runs[0] == pytest.approx(runs[1], rel=1e-3)


def test_checkpoint_and_save_load_roundtrip(tmp_path):
    """Checks that checkpoint and save load roundtrip."""
    x, y = synthetic_cycles(n=240, seed=5)
    path = tmp_path / "best.keras"
    model, _ = train_model(x[:160], y[:160], x[160:], y[160:], batch_size=64,
                           max_epochs=2, verbose=0, checkpoint_path=str(path))
    assert path.exists()
    reloaded = keras.saving.load_model(path)
    assert predict_cycles(reloaded, x[160:]) == pytest.approx(
        predict_cycles(model, x[160:]), abs=1e-4)


def test_float16_and_float32_inputs_give_the_same_predictions():
    """Checks that float16 and float32 inputs give the same predictions."""
    x, y = synthetic_cycles(n=120, seed=6)
    model, _ = train_model(x[:80], y[:80], x[80:], y[80:], batch_size=64, max_epochs=1, verbose=0)
    assert predict_cycles(model, x[80:]) == pytest.approx(
        predict_cycles(model, x[80:].astype("float32")), abs=1e-6)


def test_bad_shapes_are_rejected():
    """Checks that bad shapes are rejected."""
    x, y = synthetic_cycles(n=60)
    with pytest.raises(ValueError):
        train_model(x[:, :3], y, x[:, :3], y, verbose=0)           # 3 bands instead of 4
    with pytest.raises(ValueError):
        train_model(x, y[:-1], x, y, verbose=0)                    # label count mismatch
    with pytest.raises(ValueError):
        train_model(x, y, x, y, weighting="class_recording", verbose=0)   # ids missing
