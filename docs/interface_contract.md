# Interface contract: app <-> heart-sound model

**Version 1.** For the app team (Heaven and Sara). Written by the ML side.
If anything here disagrees with `ml/artifacts/heart_adaboost/bundle.json`, the bundle wins; tell the ML side.

> **Status: research prototype, not a medical device.** In leave-one-database-out tests (a recording
> device the model has not seen) its accuracy is close to chance. The app must never present the
> result as a diagnosis. Suggested wording: *"Experimental screening hint, not a medical result."*

## 1. How the pieces fit

```
app (Flutter, app/)  --HTTP POST .wav bytes-->  ml/src/serve.py  -->  model in ml/artifacts/heart_adaboost/
                     <-------- JSON ----------
```

* **Backend = `ml/src/serve.py`.** It does everything: resampling, filtering, finding the heartbeats,
  computing the 124 features, running the model. **The app does not reimplement any of this.** It records
  audio, sends the file, shows the answer.
* **Frontend = `app/`.** Do not add a second server; extend this one if something is missing.
* The model is stored two ways with identical answers: a folder of JSON files (`bundle.json`, `model.json`)
  and one file `heart_model.pkl` (plain data, checked by `heart_model.pkl.sha256`).

## 2. Running the server (development)

From the repository root, with the ML virtual environment active:

```
python ml/src/serve.py                  # http://127.0.0.1:8000   (this computer only)
python ml/src/serve.py --host 0.0.0.0   # reachable from other devices on the same Wi-Fi
python ml/src/serve.py --port 5000 --cors
```

Which address the app uses:

| App runs on | Base URL |
|---|---|
| Android emulator | `http://10.0.2.2:8000` (the emulator's name for the host computer) |
| iOS simulator, desktop, Flutter web | `http://127.0.0.1:8000` (web also needs `--cors`) |
| Real phone | `http://<computer's Wi-Fi IP>:8000`, server started with `--host 0.0.0.0`; allow Python through the firewall |

There is **no login and no encryption**. Use it only on a trusted network. A public deployment needs
HTTPS and authentication first (open item, section 9).

## 3. Endpoints

### `GET /health`
Returns `200` and `{"status": "ok", "model": {"threshold": ..., "n_features": 124, "min_duration_s": 5.0, "trained_on": {...}, "warning": "..."}}`.
Call it when the app starts to know whether the server is reachable.

### `POST /predict`
* **Body:** the bytes of a `.wav` file. No multipart, no base64. Header `Content-Type: audio/wav` (informational).
* **Audio:**
  * WAV, **mono** preferred (if there are several channels only the first is used), 16-bit PCM recommended.
  * **Any sampling rate** (the server resamples). At least 1 kHz is needed; 4 kHz or more is comfortable.
  * **Length: at least 5 s; 10 to 30 s recommended.** Shorter recordings are answered `unsure`.
  * Maximum body size 30 MB.
* **Recording advice for the hardware:** quiet room, patient still and breathing normally, no talking,
  stethoscope held steady on the chest. Noise is the main reason for `unsure`.

**Response `200`:**

| Field | Type | Meaning |
|---|---|---|
| `label` | `"normal"`, `"abnormal"` or `"unsure"` | The result. `unsure` means *retake the recording*. |
| `score` | number 0..1 or `null` | Model probability of "abnormal". `null` when `label` is `unsure` for a quality reason. |
| `threshold` | number | `label` is `abnormal` when `score > threshold`. (`0.2705001722...` in the current bundle.) |
| `reason` | text | Empty unless `label` is `unsure`; a sentence the app may show to the user. |
| `n_cycles` | integer | Complete heartbeats found. |
| `heart_rate_bpm` | number or `null` | Median heart rate from the found beats (`null` if none). |
| `duration_s` | number | Length of the recording received. |

`unsure` is a normal answer, not an error: show *"Please retake the recording"* and the `reason`.

**Errors** (`{"error": "<text>"}`):

| Status | When |
|---|---|
| 400 | Empty body, or the bytes are not readable audio |
| 404 | Unknown path |
| 405 | `GET /predict` |
| 411 | No `Content-Length` header |
| 413 | Body larger than 30 MB |
| 500 | Unexpected server error (no details are given to the client) |

### Dart example (written by the ML side; not compiled, please test)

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

## 4. Exact processing parameters (done on the server; listed for reference and tests)

| Step | Value |
|---|---|
| Resample to | **1000 Hz** |
| Band-pass | **25 to 400 Hz** |
| Spike removal | on |
| Normalisation | **IQR** (robust scaling) |
| Preprocessing version | `v1` |
| Segmentation | automatic envelope method `envelope_auto_v1` (no ECG, no labels); every setting is in `bundle.json` under `segmentation.settings` |
| Minimum usable cycles | 2 complete heart cycles |
| Minimum recording length | 5 s |
| Features | the 124 Potes features, in the order of `bundle.json` `feature_names` (`m_RR`, `sd_RR`, ... `MFCC_Dia_c12`) |
| Model | AdaBoost-abstain: 100 decision stumps, NaN features abstain |

## 5. Model input and output shapes

| | Shape | Type | Notes |
|---|---|---|---|
| Model input | `(1, 124)` | float64 | NaN allowed (that stump abstains) |
| Model output | scalar | float in 0..1 | probability of "abnormal"; compared with `threshold` |
| Stumps (`model.json`) | 100 entries | JSON | feature index, cut value, votes; plain numbers, readable from any language |

A native on-device (Dart) model would also need the segmentation and the 124 features reimplemented
exactly, which is a large job; that is why the server approach is used. See section 9.

## 6. Golden test files

In `ml/artifacts/heart_adaboost/golden/`:

* `golden.wav`: 20 s, 2000 Hz, mono, 16-bit (the first 20 s of PhysioNet recording a0001).
* `expected.json`: the answer this bundle must give.

**Test:** `POST` the bytes of `golden.wav` to `/predict`. Expected (current bundle):

```json
{"label": "abnormal", "score": 0.7806984424208445, "threshold": 0.2705001722122746,
 "reason": "", "n_cycles": 20, "heart_rate_bpm": 61.601642710472284, "duration_s": 20.0}
```

Pass if `label` and `n_cycles` are equal and `score` differs by less than `1e-6` (stored in
`expected.json` as `score_tolerance`). The recording was part of the training data, so this checks that the
pipeline is unchanged, **not** that the model is accurate. Whenever the model is retrained
(`run_train.py --stage export-model`) the golden files and the numbers above change; update this section then.

Two more checks the app team can run without the ML side:
* a 2-second recording must return `label: "unsure"`, `score: null`;
* random bytes must return `400`.

## 7. What the screens must show

* Always show that the result is experimental (see the note at the top).
* `unsure`: "Please retake the recording" with `reason`.
* `abnormal` / `normal`: the label; showing the `score` as a percentage is discouraged (it is not a calibrated probability).
* Server unreachable or error: a message that the analysis is unavailable. Never invent a result.

## 8. Changing this contract

The ML side bumps the version at the top and tells the app team whenever a field, a status code or a
parameter changes. The app team asks the ML side before relying on anything not written here.

## 9. Open items

- [ ] Final holdout result (database `b`) to be added to the model's `info` and to the app's "about" screen.
- [ ] Decide where the server runs for the demo (a laptop on the same Wi-Fi is enough for a graduation demo).
- [ ] Public deployment needs HTTPS and authentication; not done.
- [ ] On-device model: not planned. The CNN is not used (no better than chance in development), and a Dart
      port of the segmentation and the 124 features would be needed for the stumps.
