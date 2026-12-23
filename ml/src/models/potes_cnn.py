"""Potes et al. (2016) four-band CNN for normal/abnormal heart sounds (Keras).

This file is independent of the rest of the project (it imports only numpy and
Keras), so it can run in Colab without installing the repository.

Input: one cardiac cycle, as ``(4, 2500)`` = 4 frequency bands x 2500 samples
(2.5 s at 1000 Hz, zero-padded), exactly the layout of ``x`` in
``cnn_cycles.npz``. Output: the probability that the cycle is abnormal.

Architecture (paper, Fig. 2 and section 2.4). Each band has its own branch::

    Conv1D(8 filters, kernel 5) -> ReLU -> MaxPool(2)
    Conv1D(4 filters, kernel 5) -> ReLU -> MaxPool(2) -> Dropout(25%) -> Flatten

The four flattened branches (4 x 622 x 4 = 9,952 values) are concatenated and
go through ``Dense(20) + ReLU (L2) -> Dropout(50%) -> Dense(1, sigmoid)``.
The model has 199,929 parameters; the first convolutions use 'valid' padding,
which is what gives the 9,952 inputs of the released Potes network.

Training (paper, section 3.2): Adam with learning rate 0.0007, batch size 1024,
up to 200 epochs, early stopping when the loss stops decreasing, binary
cross-entropy.

Choices the paper does not fix (assumptions made here):
  * L2 strength on the hidden layer: 1e-3.
  * Early stopping watches the validation loss, patience 15 epochs, and the
    best weights are restored.
  * The 25% dropout is applied per branch after the second pooling.
  * One sigmoid output (as in the paper). The released code has two outputs
    and uses the second; the two are equivalent.
  * Class imbalance is handled with sample weights (see ``make_sample_weights``).

Class imbalance (the data is about 20% abnormal, and very uneven per database):
  * Default ``weighting="class"``: every cycle is weighted so that normal and
    abnormal cycles carry equal total weight in the loss.
  * ``weighting="class_recording"`` additionally gives every RECORDING the same
    weight inside its class, so long recordings stop dominating (a 35 s
    recording has ~35 cycles, an 8 s one ~10). Try it as an experiment.
  * Do not resample or discard data. The decision threshold is tuned later, at
    recording level, on training data only.
  * Weights do not remove "database shortcuts" (e.g. one database being 95%
    normal). Only leave-one-database-out evaluation reveals those.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import ArrayLike

try:
    import keras
except ImportError:  # older TensorFlow installs
    from tensorflow import keras

layers = keras.layers
regularizers = keras.regularizers

N_BANDS = 4
CYCLE_LENGTH = 2500
WEIGHTING_MODES = ("none", "class", "class_recording")


# -------------------------------------------------------------------- model
def _branch(inputs, band: int, n_bands: int, conv_dropout: float):
    """Builds the convolutional branch of one frequency band.

    Args:
        inputs: Tensor of shape ``(batch, n_bands, length)``.
        band: Index of the band this branch reads (0-based).
        n_bands: Total number of bands.
        conv_dropout: Dropout rate applied after the second pooling.

    Returns:
        The flattened branch output tensor.
    """
    name = f"band{band + 1}"
    x = layers.Cropping1D((band, n_bands - band - 1), name=f"{name}_select")(inputs)
    x = layers.Permute((2, 1), name=f"{name}_steps_last")(x)          # (length, 1)
    x = layers.Conv1D(8, 5, name=f"{name}_conv1")(x)
    x = layers.ReLU(name=f"{name}_relu1")(x)
    x = layers.MaxPooling1D(2, name=f"{name}_pool1")(x)
    x = layers.Conv1D(4, 5, name=f"{name}_conv2")(x)
    x = layers.ReLU(name=f"{name}_relu2")(x)
    x = layers.MaxPooling1D(2, name=f"{name}_pool2")(x)
    x = layers.Dropout(conv_dropout, name=f"{name}_dropout")(x)
    return layers.Flatten(name=f"{name}_flatten")(x)


def build_potes_cnn(n_bands: int = N_BANDS, length: int = CYCLE_LENGTH,
                    l2: float = 1e-3, conv_dropout: float = 0.25,
                    dense_dropout: float = 0.5, hidden_units: int = 20):
    """Builds the four-band Potes CNN (not yet compiled).

    Args:
        n_bands: Number of frequency bands (one branch each).
        length: Samples per cycle (2500 = 2.5 s at 1000 Hz).
        l2: L2 penalty on the hidden dense layer's weights.
        conv_dropout: Dropout rate after each branch's second pooling.
        dense_dropout: Dropout rate after the hidden dense layer.
        hidden_units: Size of the hidden dense layer.

    Returns:
        A Keras model mapping ``(batch, n_bands, length)`` to
        ``(batch, 1)`` abnormal-probabilities.
    """
    inputs = keras.Input(shape=(n_bands, length), name="bands")
    branches = [_branch(inputs, b, n_bands, conv_dropout) for b in range(n_bands)]
    x = layers.Concatenate(name="concat")(branches)
    x = layers.Dense(hidden_units, activation="relu",
                     kernel_regularizer=regularizers.l2(l2), name="hidden")(x)
    x = layers.Dropout(dense_dropout, name="hidden_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="abnormal_probability")(x)
    return keras.Model(inputs, outputs, name="potes_cnn")


def compile_model(model, learning_rate: float = 7e-4) -> None:
    """Compiles a model with the paper's optimizer and loss.

    Args:
        model: Model from ``build_potes_cnn``.
        learning_rate: Adam learning rate (paper: 0.0007).
    """
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc")])


# ------------------------------------------------------------------ weights
def make_sample_weights(y: ArrayLike, recording_ids: Optional[ArrayLike] = None,
                        mode: str = "class") -> np.ndarray:
    """Computes per-cycle weights that counter class imbalance.

    Args:
        y: ``(n,)`` labels, 0 or 1, one per cycle.
        recording_ids: ``(n,)`` recording id of each cycle. Required for
            ``mode="class_recording"``.
        mode: ``"none"`` (all weights 1); ``"class"`` (normal and abnormal
            cycles carry equal total weight); ``"class_recording"`` (as
            ``"class"``, and in addition every recording carries equal weight
            inside its class).

    Returns:
        ``(n,)`` float weights whose mean is 1, so the loss keeps its usual
        scale.

    Raises:
        ValueError: If the mode is unknown, ``recording_ids`` is missing when
            needed, or ``y`` has only one class.
    """
    y = np.asarray(y).astype(int)
    if mode not in WEIGHTING_MODES:
        raise ValueError(f"mode must be one of {WEIGHTING_MODES}, got {mode!r}")
    n = len(y)
    if mode == "none":
        return np.ones(n, dtype=np.float32)
    if len(np.unique(y)) < 2:
        raise ValueError("y contains one class only; class weights are undefined")
    if mode == "class":
        base = np.ones(n)
    else:
        if recording_ids is None:
            raise ValueError("recording_ids is required for mode='class_recording'")
        ids = np.asarray(recording_ids)
        if len(ids) != n:
            raise ValueError("recording_ids must have one entry per cycle")
        _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
        base = 1.0 / counts[inverse]                    # each recording sums to 1
    weights = np.empty(n)
    for label in (0, 1):
        in_class = y == label
        weights[in_class] = base[in_class] / base[in_class].sum() * (n / 2.0)
    return weights.astype(np.float32)


# ------------------------------------------------------------------- batches
class CycleBatches(keras.utils.Sequence):
    """Serves batches from a float16 cycle array, converting each to float32.

    Holding the data as float16 and converting one batch at a time keeps
    memory use low (the full training set is ~1.3 GB in float16).

    Args:
        x: ``(n, bands, length)`` cycles (any float dtype).
        y: ``(n,)`` labels.
        sample_weight: Optional ``(n,)`` weights.
        batch_size: Cycles per batch.
        shuffle: Reshuffle at the end of every epoch.
        seed: Seed of the shuffling.
    """

    def __init__(self, x: np.ndarray, y: ArrayLike,
                 sample_weight: Optional[np.ndarray] = None, batch_size: int = 1024,
                 shuffle: bool = False, seed: int = 0) -> None:
        """Stores the data and prepares the (optionally shuffled) row order.

        Args:
            x: ``(n, bands, length)`` cycles.
            y: ``(n,)`` labels.
            sample_weight: Optional per-cycle weights.
            batch_size: Cycles per batch.
            shuffle: Reshuffle after every epoch.
            seed: Seed of the shuffling.
        """
        super().__init__()
        self.x = x
        self.y = np.asarray(y, dtype=np.float32)
        self.sample_weight = sample_weight
        self.batch_size = batch_size
        self.shuffle = shuffle
        self._rng = np.random.default_rng(seed)
        self._order = np.arange(len(x))
        if shuffle:
            self._rng.shuffle(self._order)

    def __len__(self) -> int:
        """Number of batches in one epoch."""
        return int(np.ceil(len(self.x) / self.batch_size))

    def __getitem__(self, index: int):
        """Returns batch ``index``: ``(x, y)`` or ``(x, y, sample_weight)`` as float32 arrays."""
        rows = np.sort(self._order[index * self.batch_size:(index + 1) * self.batch_size])
        xb = np.asarray(self.x[rows], dtype=np.float32)
        if self.sample_weight is None:
            return xb, self.y[rows]
        return xb, self.y[rows], self.sample_weight[rows]

    def on_epoch_end(self) -> None:
        """Reshuffles the row order after each epoch when shuffling is on."""
        if self.shuffle:
            self._rng.shuffle(self._order)


# ------------------------------------------------------------------ training
def _check_arrays(name: str, x: np.ndarray, y: ArrayLike) -> None:
    """Validates the shape of a cycle array and its labels."""
    if x.ndim != 3 or x.shape[1:] != (N_BANDS, CYCLE_LENGTH):
        raise ValueError(f"{name}: expected shape (n, {N_BANDS}, {CYCLE_LENGTH}), "
                         f"got {x.shape}")
    if len(y) != len(x):
        raise ValueError(f"{name}: x has {len(x)} cycles but y has {len(y)} labels")


def train_model(x_train: np.ndarray, y_train: ArrayLike,
                x_val: np.ndarray, y_val: ArrayLike,
                recording_ids_train: Optional[ArrayLike] = None,
                recording_ids_val: Optional[ArrayLike] = None,
                weighting: str = "class", learning_rate: float = 7e-4,
                batch_size: int = 1024, max_epochs: int = 200, patience: int = 15,
                l2: float = 1e-3, seed: int = 0, checkpoint_path: Optional[str] = None,
                verbose: int = 2):
    """Trains the Potes CNN with early stopping.

    Args:
        x_train: ``(n, 4, 2500)`` training cycles (float16 or float32).
        y_train: ``(n,)`` training labels (0 normal, 1 abnormal).
        x_val: ``(m, 4, 2500)`` validation cycles, used for early stopping.
        y_val: ``(m,)`` validation labels.
        recording_ids_train: Recording id per training cycle (needed for
            ``weighting="class_recording"``).
        recording_ids_val: Same for the validation cycles.
        weighting: ``"none"``, ``"class"`` or ``"class_recording"`` (see
            ``make_sample_weights``). The same scheme weights the validation
            loss, so early stopping sees the balanced objective.
        learning_rate: Adam learning rate.
        batch_size: Cycles per batch.
        max_epochs: Upper limit of epochs.
        patience: Epochs without improvement of the validation loss before
            stopping; the best weights are restored.
        l2: L2 penalty on the hidden layer.
        seed: Random seed (weights, dropout, batch order).
        checkpoint_path: If given, the best model so far is saved there after
            every improvement (e.g. a ``.keras`` file on Google Drive, so a
            disconnected Colab session loses nothing).
        verbose: Keras verbosity (0 silent, 1 progress bar, 2 one line/epoch).

    Returns:
        ``(model, history)``: the trained model (best weights restored) and the
        Keras ``History`` with per-epoch loss and AUC.

    Raises:
        ValueError: If array shapes or the weighting mode are invalid.
    """
    _check_arrays("train", x_train, y_train)
    _check_arrays("validation", x_val, y_val)
    keras.utils.set_random_seed(seed)

    train_w = make_sample_weights(y_train, recording_ids_train, weighting)
    val_w = make_sample_weights(y_val, recording_ids_val, weighting)
    train_data = CycleBatches(x_train, y_train, train_w, batch_size, shuffle=True, seed=seed)
    val_data = CycleBatches(x_val, y_val, val_w, batch_size, shuffle=False)

    model = build_potes_cnn(l2=l2)
    compile_model(model, learning_rate)
    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                               restore_best_weights=True)]
    if checkpoint_path:
        callbacks.append(keras.callbacks.ModelCheckpoint(
            checkpoint_path, monitor="val_loss", save_best_only=True))
    history = model.fit(train_data, validation_data=val_data, epochs=max_epochs,
                        callbacks=callbacks, verbose=verbose)
    return model, history


def predict_cycles(model, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Predicts the abnormal-probability of every cycle, batch by batch.

    Args:
        model: A trained Potes CNN.
        x: ``(n, 4, 2500)`` cycles (float16 or float32).
        batch_size: Cycles per batch.

    Returns:
        ``(n,)`` probabilities in [0, 1].
    """
    out = [model.predict_on_batch(np.asarray(x[i:i + batch_size], dtype=np.float32))
           for i in range(0, len(x), batch_size)]
    return np.concatenate(out).ravel() if out else np.zeros(0, dtype=np.float32)
