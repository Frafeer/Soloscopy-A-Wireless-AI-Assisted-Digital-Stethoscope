# Proposal: running the heart model in Flutter

Written by the ML side. **Short answer: keep the Python server for the demo (already working).
The AdaBoost stumps are trivial to run in Flutter, but they are only the last of seven steps;
the other six (turning audio into 124 numbers) are the real work.**

## 1. What the AdaBoost-abstain model is

`ml/artifacts/heart_adaboost/model.json` is plain JSON (9.5 KB): a `bias`, a `probability_scale`,
and 100 stumps `{feature, threshold, alpha}`. Scoring one recording is a loop of 100 comparisons:

```
total = bias
for each stump:  v = features[stump.feature]
                 if v is missing (null/NaN): add nothing
                 else: total += alpha if v >= threshold else -alpha
probability = 1 / (1 + exp(-clamp(probability_scale * total, -500, 500)))
abnormal  <=>  probability > threshold      (threshold is in bundle.json)
```

* Dart implementation: `docs/flutter/adaboost_abstain.dart` (about 60 lines).
* Exactness test: `docs/flutter/adaboost_abstain_test.dart` with
  `ml/artifacts/heart_adaboost/flutter/adaboost_test_vectors.json` (68 feature rows with the exact Python
  answers, including missing values, an all-missing row and values exactly on a threshold).
* Python proves the written rule is exact: `score_from_spec` in `ml/src/export/flutter_export.py` reproduces
  the model to 2e-16 on all 68 cases.
* **Neither Dart file has been compiled** (no Dart SDK on the ML side). The test vectors are what make the
  port safe.

## 2. The catch: the stumps need 124 features

The model's input is not audio; it is the 124 Potes features. Computing them on the phone means porting
these steps (all in `ml/src/`), each with a check in `stages_golden.json` (same folder as the vectors):

| # | Step | Python source | What the port must do | Check against | Difficulty |
|---|---|---|---|---|---|
| 1 | Resample to 1000 Hz | `data/preprocessing.py` (`librosa.resample`, default `soxr_hq`) | Exact soxr output is not realistic. Make the app record at 4000 or 8000 Hz and decimate by an integer factor with an anti-alias FIR. Results differ slightly. | `preprocessed.head` (loose) and the final score | medium |
| 2 | Band-pass 25-400 Hz | same (`butter(4, [25,400], sos)` + `sosfiltfilt`) | Order-4 Butterworth as second-order sections, run forward and backward with scipy's edge padding | `preprocessed.head` | medium |
| 3 | Spike removal | same (`remove_spikes`, Schmidt 2010) | 0.5 s windows, threshold 3 x median of window maxima, silence between zero crossings | `preprocessed.head` | medium |
| 4 | Normalise | same (median / inter-quartile range) | trivial | `preprocessed.head` | easy |
| 5 | Find heartbeats | `data/segmentation_auto.py` | Shannon envelope (20 ms moving average), FFT autocorrelation, peak finding (`scipy.signal.find_peaks`: distance and prominence), dynamic-programming labelling, sound edges | `cycles.items` (tolerance 2 samples) | **hard** |
| 6 | 124 features | `data/features.py` | interval statistics, skewness/kurtosis, Hamming-window DFT band powers (n_fft 1024, 9 bands x 4 states), 13 MFCCs per state (librosa mel filter bank: n_fft 128, hop 32, 20 mels, 25-400 Hz) | `features.values` (1e-4 relative) | **hard** |
| 7 | Stumps | `models/adaboost_abstain.py` | the 60 lines above | `adaboost_test_vectors.json` | done |

Rough effort, **my estimate, not a measurement**: steps 1 to 4 about a week; step 5 one to two weeks; step 6
one to two weeks including tests; so several weeks for one experienced developer. An FFT package for Dart
(for example `fftea`; check it is maintained) removes the need to write an FFT.

The port will not be bit-identical (step 1 in particular). Judge it by the final score and label on a set of
recordings (target: the same label as the server on nearly all of them), not by every intermediate number.

## 3. Options

| | A. Server (built) | B. Server + offline fallback | C. Full on-device port |
|---|---|---|---|
| Works offline | no | partly | yes |
| Audio leaves the phone | yes | yes (when online) | no |
| Same result as the Python model | exact | exact online | approximately |
| Effort left | none (fill in the contract) | = C, later | several weeks |
| Update the model | replace files on the server | both | ship a new `model.json` |
| Risk | needs a reachable server | | silent drift from Python if tests are skipped |

Also possible but not recommended here: embedding Python in the app (for example Chaquopy on Android).
It is large and not available on iOS.

## 4. Recommendation

1. **Graduation demo: option A.** It is finished and tested; it needs the laptop on the same Wi-Fi.
2. **If offline use is required:** do option C in the order of the table, each step committed
   with its check from `stages_golden.json`. Step 7 can be done today.
3. Do not start the port before the model is final: every retrain changes `model.json` and the vectors.
   Regenerate them with one command: `python ml/src/export/flutter_export.py ml/artifacts/heart_adaboost`.
4. Be clear in the app and report that the model is a prototype (close to chance on unseen devices).

## 5. The CNN and TFLite

`ml/src/export/tflite_exporter.py` converts the Keras CNN to `.tflite` (801 KB; 414 KB in float16; 218 KB
8-bit) and proves it matches Keras (largest difference 3e-6 in float32, on your real model). In Flutter it
would run with a TFLite package (for example `tflite_flutter`; check it supports the target platforms) on
tensors of shape `(1, 4, 2500)`.

**It is not recommended for the app now.** The CNN needs steps 1-5 above plus four FIR band filters and the
cycle cutting, and in the project's leave-one-database-out tests it was no better than chance (mean MAcc 0.47).
The server can use it already (`serve.py --cnn potes_cnn.tflite`) for experiments. Re-open this when a better
CNN exists.
