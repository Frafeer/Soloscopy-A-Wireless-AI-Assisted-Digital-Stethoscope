# Interface contract: app <-> heart-sound model

**Version 2.1.** For the app team (Heaven and Sara). Written by the ML side.
If anything here disagrees with `ml/artifacts/heart_adaboost/bundle.json`, the bundle wins; tell the ML side.

> **Status: research prototype, not a medical device.** In leave-one-database-out tests (a recording
> device the model has not seen) its accuracy is close to chance. The app must never present the
> result as a diagnosis. Suggested wording: *"Experimental screening hint, not a medical result."*

Changes since version 1: new response field `cnn_score` (always present, usually `null`); optional CNN
(TFLite) branch; exact CNN parameters; Flutter hand-over files; more golden files; line-ending fix for
bundles (section 8); measured performance added (section 7a, includes the one-time test result).

## 1. How the pieces fit

```
app (Flutter, app/)  --HTTP POST .wav bytes-->  ml/src/serve.py  -->  model in ml/artifacts/heart_adaboost/
                     <-------- JSON ----------                         (optional: ml/artifacts/potes_cnn.tflite)
```

* **Backend = `ml/src/serve.py`.** It does everything: resampling, filtering, finding the heartbeats,
  computing the 124 features, running the model. **The app does not reimplement any of this** (the
  alternative is discussed in `docs/flutter_deployment_proposal.md`). It records audio, sends the file,
  shows the answer.
* **Frontend = `app/`.** Do not add a second server; extend this one if something is missing.
* The model is a folder of plain JSON files (`bundle.json`, `model.json`), readable from any language.

## 2. Running the server (development)

From the repository root, with the ML virtual environment active:

```
python ml/src/serve.py                  # http://127.0.0.1:8000   (this computer only)
python ml/src/serve.py --host 0.0.0.0   # reachable from other devices on the same Wi-Fi
python ml/src/serve.py --port 5000 --cors
python ml/src/serve.py --cnn ml/artifacts/potes_cnn.tflite    # optional: Potes OR-rule ensemble
```

| App runs on | Base URL |
|---|---|
| Android emulator | `http://10.0.2.2:8000` (the emulator's name for the host computer) |
| iOS simulator, desktop, Flutter web | `http://127.0.0.1:8000` (web also needs `--cors`) |
| Real phone | `http://<computer's Wi-Fi IP>:8000`, server started with `--host 0.0.0.0`; allow Python through the firewall |

There is **no login and no encryption**. Use it only on a trusted network. A public deployment needs
HTTPS and authentication first (open item, section 10).

## 3. Endpoints

### `GET /health`
`200` and `{"status": "ok", "model": {"threshold": ..., "n_features": 124, "min_duration_s": 5.0, "cnn": false, "trained_on": {...}, "warning": "..."}}`.
Call it when the app starts to know whether the server is reachable.

### `POST /predict`
* **Body:** the bytes of a `.wav` file. No multipart, no base64. Header `Content-Type: audio/wav` (informational).
* **Audio:** WAV, **mono** preferred (with several channels only the first is used), 16-bit PCM recommended;
  **any sampling rate** (the server resamples; at least 1 kHz is needed, 4 kHz or more is comfortable);
  **at least 5 s, 10 to 30 s recommended**; at most 30 MB. Shorter recordings are answered `unsure`.
* **Recording advice for the hardware:** quiet room, patient still and breathing normally, no talking,
  stethoscope held steady on the chest. Noise is the main reason for `unsure`.

**Response `200`:**

| Field | Type | Meaning |
|---|---|---|
| `label` | `"normal"`, `"abnormal"` or `"unsure"` | The result. `unsure` means *retake the recording*. |
| `score` | number 0..1 or `null` | AdaBoost probability of "abnormal". `null` when `unsure` for a quality reason. |
| `threshold` | number | The AdaBoost decision threshold (in `bundle.json`). |
| `reason` | text | Empty unless `label` is `unsure`; a sentence the app may show. |
| `n_cycles` | integer | Complete heartbeats found. |
| `heart_rate_bpm` | number or `null` | Median heart rate from the found beats (`null` if none). |
| `duration_s` | number | Length of the recording received. |
| `cnn_score` | number 0..1 or `null` | Mean CNN probability; `null` unless the server runs with `--cnn` and the CNN found usable cycles. |

Decision rule: **without the CNN** `abnormal` when `score > threshold`. **With the CNN** (Potes's OR rule)
`abnormal` when `score > threshold` **or** `cnn_score > <CNN threshold>`; `unsure_margin` is then ignored.
`unsure` is a normal answer, not an error: show *"Please retake the recording"* and the `reason`.

**Errors** (`{"error": "<text>"}`): `400` empty body or unreadable audio; `404` unknown path; `405`
`GET /predict`; `411` no `Content-Length`; `413` body over 30 MB; `500` unexpected server error.

### Dart example (not compiled; please test)

```dart
import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;

Future<Map<String, dynamic>> predict(File wav, String baseUrl) async {
  final res = await http.post(Uri.parse('$baseUrl/predict'),
      headers: {'Content-Type': 'audio/wav'}, body: await wav.readAsBytes());
  final body = jsonDecode(res.body) as Map<String, dynamic>;
  if (res.statusCode != 200) throw Exception(body['error']);
  return body;
}
```

## 4. Exact processing parameters (done on the server; for reference and for any on-device port)

**Audio to signal** (`ml/src/data/preprocessing.py`, in this order):

| Step | Value |
|---|---|
| Resample to | **1000 Hz** (`librosa.resample`, default resampler `soxr_hq`) |
| Band-pass | **Butterworth, order 4, 25 to 400 Hz**, second-order sections, **zero-phase** (`sosfiltfilt`, forward + backward) |
| Spike removal | Schmidt et al. 2010: 0.5 s windows; while a window's maximum exceeds **3 x** the median window maximum, silence the spike between the zero crossings around the peak |
| Normalisation | **IQR**: `(x - median) / (Q3 - Q1)` |
| Preprocessing version | `v1` |

**Heartbeats** (`ml/src/data/segmentation_auto.py`, method `envelope_auto_v1`, no ECG, no labels): normalised
Shannon-energy envelope (20 ms moving average) -> autocorrelation gives heart-cycle length (40 to 160 bpm
searched) and systolic interval -> envelope peaks -> dynamic programme labels alternating S1/S2 -> sound
edges where the envelope falls below 8% of the peak (never wider than 240 ms) -> a cycle is S1, S2, next S1
(0.3 to 2.5 s). Every setting is in `bundle.json` under `segmentation.settings`.
Minimum usable cycles: **2**. Minimum recording length: **5 s**.

**Features** (`ml/src/data/features.py`): 124 = 36 time + 36 power + 52 MFCC, in the order of
`bundle.json` `feature_names`.
* time: mean and SD of RR, S1, S2, systole, diastole intervals and their ratios, amplitude ratios, skewness and kurtosis per state;
* power: Hamming-window DFT (n_fft 1024), median power per state in 9 bands
  (25-45, 45-65, 65-85, 85-105, 105-125, 125-150, 150-200, 200-300, 300-400 Hz);
* MFCC: 13 coefficients per state (n_fft 128, hop 32, 20 mel bands, 25 to 400 Hz), averaged over cycles.

**Model:** AdaBoost-abstain, 100 stumps, NaN features abstain (`model.json`).

## 5. Model input and output shapes

| | Shape | Type | Notes |
|---|---|---|---|
| AdaBoost input | `(1, 124)` | float64 | NaN / `null` allowed (that stump abstains) |
| AdaBoost output | scalar | float 0..1 | probability of "abnormal" |
| CNN input (`.tflite`) | `(1, 4, 2500)` | float32 | ONE cardiac cycle: 4 bands x 2500 samples (2.5 s at 1000 Hz), zero-padded at the end |
| CNN output | `(1, 1)` | float32 | probability that the cycle is abnormal (sigmoid) |

**CNN band split** (`ml/src/data/cnn_data.py`): the preprocessed signal is filtered into 4 bands with zero-phase
FIR filters (61 taps, `firwin`, applied forward and backward): band 1 low-pass 45 Hz, band 2 band-pass 45-80 Hz,
band 3 band-pass 80-200 Hz, band 4 high-pass 200 Hz (the signal is already limited to 400 Hz). A cycle runs from
its S1 start to the next S1 start; cycles longer than 2.5 s are dropped. The recording's CNN score is the **mean**
of the cycle probabilities. The `.tflite` is written by `ml/src/export/tflite_exporter.py` together with
`potes_cnn.tflite.json` (shapes, band edges, CNN threshold, verification against Keras).

## 6. Golden test files

All in `ml/artifacts/heart_adaboost/` (regenerated whenever the model is retrained; the numbers below are for
the bundle currently in the repository):

| File | Use |
|---|---|
| `golden/golden.wav` | 20 s, 2000 Hz, mono, 16-bit (first 20 s of PhysioNet recording a0001). POST it to `/predict`. |
| `golden/expected.json` | The answer to that request. |
| `flutter/adaboost_test_vectors.json` | 68 feature rows with exact scores: test the Dart stumps (`docs/flutter/adaboost_abstain_test.dart`). |
| `flutter/stages_golden.json` | For `golden.wav`: start of the preprocessed signal, the 20 cycles, the 124 features, the score. For testing an on-device port stage by stage. |
| `flutter/model.json` | Copy of the model for the app's assets. |

**Server test:** POST the bytes of `golden.wav`. Expected (current bundle):

```json
{"label": "abnormal", "score": 0.7806984424208445, "threshold": 0.2705001722122746,
 "reason": "", "n_cycles": 20, "heart_rate_bpm": 61.601642710472284, "duration_s": 20.0,
 "cnn_score": null}
```

Pass if `label` and `n_cycles` are equal and `score` differs by less than `1e-6`. The recording was part of the
training data, so this checks that the pipeline is unchanged, **not** that the model is accurate.

Two more checks without the ML side: a 2-second recording returns `label: "unsure"`, `score: null`;
random bytes return `400`.

## 7. What the screens must show

* Always show that the result is experimental (note at the top).
* `unsure`: "Please retake the recording" with `reason`.
* `abnormal` / `normal`: the label; do not show `score` as a percentage (it is not a calibrated probability).
* Server unreachable or error: say the analysis is unavailable. Never invent a result.

## 7a. Measured performance (be honest with users)

One-time test on database `b` (489 recordings from a source never used in training, tested once on 2026-12-04
with exactly the model in `ml/artifacts/heart_adaboost`, threshold 0.2705):

| | |
|---|---|
| Sensitivity (abnormal recordings found) | 0.875 (91 of 104) |
| Specificity (normal recordings called normal) | **0.200** (77 of 385) |
| MAcc = (Se + Sp) / 2 | 0.537 (0.5 = guessing) |
| ROC-AUC | 0.608 |
| Accuracy | 0.344, **worse than always answering "normal" (0.787)** |

So the model raises a false alarm for about 4 in 5 healthy recordings from a new source. Other numbers
(development data, `ml/outputs/physionet2016/runs/`): leave-one-database-out mean MAcc 0.43 (chance level);
random split inside the databases 0.62 (optimistic: no patient ids, recordings of one person on both sides).
The CNN was also at chance (mean MAcc 0.47), so the app uses the AdaBoost model only.

## 8. Files and line endings

Model files must be byte-for-byte the same on every computer. Version 1 bundles written on Windows had
Windows line endings in the checksum and failed to load on Mac and Linux. Fixed: checksums ignore line
endings and files are always written with `\n`. The repository needs the `.gitattributes` from the ML side
(`ml/artifacts/** -text`). If `load_bundle` says "does not match its recorded checksum", pull the latest
`ml/src/export/model_bundle.py` first.

## 9. Changing this contract

The ML side bumps the version at the top and tells the app team whenever a field, a status code or a
parameter changes. The app team asks the ML side before relying on anything not written here.

## 10. Open items

- [x] Holdout test on database `b` done (section 7a). The result is not stored inside `bundle.json`.
- [ ] Put the honest numbers of section 7a on the app's "about" screen.
- [ ] **Do not re-export the model** unless the ML side says so: the bundle in the repo
      (`adaboost_weighting: none`) is the one that was tested on `b`, and `b` cannot be tested again.
      If a new model is ever exported, regenerate the golden numbers above and the Flutter files.
- [ ] Decide where the server runs for the demo (a laptop on the same Wi-Fi is enough).
- [ ] Public deployment needs HTTPS and authentication; not done.
- [ ] On-device (offline) model: not planned; see `docs/flutter_deployment_proposal.md`. The CNN is not
      recommended for the app (no better than chance in development).
