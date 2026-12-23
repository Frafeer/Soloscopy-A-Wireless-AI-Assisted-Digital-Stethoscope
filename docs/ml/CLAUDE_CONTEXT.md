# SOLOSCOPY ML: CONTEXT PROMPT FOR CLAUDE

Version 2026-12-20. Paste this whole file as the first message of a new chat, then attach: the latest repo zip
(without `ml/data` and without `ml/.venv-ML`), and anything the task needs (terminal log, error text, a data zip).
Everything below was verified against the repo and its result files on 2026-12-19. If the attached repo disagrees
with this text, **the repo wins**; say so and carry on with the repo's version.

---

## 0. Your first reply in a new chat

1. Unzip the repo, list what you found, and say in 5 lines or fewer whether it matches section 12 (state).
2. Do **not** redo finished work and do not re-explain this document.
3. Ask at most one question, only if the task is truly ambiguous. Then do the task.

## 1. Who I am and how to work with me

* I am the **ML owner** of a graduation project, **new to ML/AI** and to Git. Explain things simply, in small steps.
  Never assume I understand a stack trace; if I paste an error, tell me the cause and the one command to fix it.
* **Windows 11**, **cmd** (not PowerShell, not bash) and **VS Code**. Python **3.14** (wheels are `cp314`), virtual
  environment `ml\.venv-ML` (activate: `ml\.venv-ML\Scripts\activate.bat`). Repo folder:
  `...\Soloscopy-A-Wireless-AI-Assisted-Digital-Stethoscope` (OneDrive). I run every command **from the repo root**.
  Give commands one per line in code blocks, cmd syntax, no line continuations, no Unix-only tools.
  One-time setup per computer: `pip install -e ml`.
* My chat time runs out as the chat grows: **be concise**, no long preambles, no repeating earlier answers, no unrequested
  extras. Put long material in files, not in the reply.
* My standing rules (never break them):
  1. Library files contain **no demo, plotting or printing code** (entry-point scripts such as `run_train.py` may print).
  2. **Never write inside `ml/data`** (raw data). Outputs go to `ml/outputs/...` (git-ignored).
  3. **Test with synthetic data before delivering.** Say what you could not test (Dart, Colab, my Windows machine).
  4. **Tell me exactly where every file goes** (full repo-relative path), for every file, every time.
  5. Where the Potes paper is silent, **say so and state what you chose**.
  6. All settings live in `ml/src/config.py`; no other file hard-codes paths or dataset details.
  7. **Docstrings on everything you write** (section 9a): every module, class, function, method, helper, nested function, fixture and test. No exceptions.
* **Verify what I tell you against the files.** I sometimes believe something was done when it was not (the holdout
  test, a config change). Check logs and result files, and tell me plainly when they disagree.
* Tone: kind, direct, honest. Results here are weak; never oversell, never call anything a diagnosis.

## 2. The project

**Soloscopy**: a wireless digital stethoscope graduation project (ESP32 chest piece + hearing device + optional
Flutter app with AI, "Mode 2"). Not a medical device. Tracks (see `ARCHITECTURE.md`): `hardware/` (Mai and Mariam),
`app/` Flutter (**Heaven and Sara**), `ml/` (me), `docs/` (everyone). Branch-per-track, pull requests.

**My assignment:** reproduce **Potes et al. 2016** ("Ensemble of Feature-based and Deep learning-based Classifiers
for Detection of Abnormal Heart Sounds", PhysioNet/CinC Challenge 2016 winner, score 0.8602) as exactly as
possible: AdaBoost-abstain on 124 features + 4-band CNN, final rule "abnormal if AdaBoost score > thr OR CNN score > thr",
on the PhysioNet/CinC 2016 **training-a..f** data. Database **b** is a held-out test set used **once** (done).
Development uses leave-one-database-out (LODO) over **a, c, d, e, f**.

**What diverged from `ARCHITECTURE.md`** (that file is the original plan and is out of date): the plan was log-mel CNNs
for heart and lung as on-device `.tflite`. Reality: heart only (Potes pipeline); the model is deployed as a Python
HTTP server (the app calls it; see the contract);
a TFLite export of the CNN exists but is not recommended. **Lung is not started.** `app/` is empty (a `pubspec.yaml`
and `.gitkeep` files). Do not "fix" `ARCHITECTURE.md` unless I ask.

## 3. Domain knowledge you need

**Heart sounds (PCG).** One cardiac cycle = S1 (closure of mitral/tricuspid valves, start of systole, about 130 ms) ->
systole -> S2 (aortic/pulmonic valve closure, about 105 ms) -> diastole. Murmurs fill systole/diastole. Useful energy is
roughly 25-400 Hz. Segmenting a recording into these four states is the first step of the Potes pipeline.

**Data: PhysioNet/CinC Challenge 2016 training set** (3,240 recordings, `.wav`, resampled to **2000 Hz** by the
organisers). Labels `-1` normal / `+1` abnormal; signal-quality flag `0` unsure / `1` usable. In the `.wav` folders
`REFERENCE.csv` has `id,label`; hand-corrected state annotations (MATLAB `.mat`, variable `state_ans`: start sample 1-based at 2000 Hz
and state name S1 / systole / S2 / diastole, plus noise markers `(N`, `N)`) cover recordings that are not "unsure".

| db | source (Liu et al. 2016) | recordings | abnormal | unsure | note |
|---|---|---|---|---|---|
| a | MIT (Welch Allyn Meditron) | 409 | 292 (71%) | 17 | 9 chest positions |
| b | Aalborg (Littmann E4000) | 490 | 104 (21%) | 122 | **holdout**, 8 s recordings; 25% unsure |
| c | Aristotle Univ. Thessaloniki | 31 | 24 | 4 | tiny: unreliable |
| d | Univ. Haute Alsace | 55 | 28 | 3 | tiny-ish |
| e | Dalian Univ. | 2141 (2054 annotated) | 183 (8.5%) | 213 | **77% of development data**; healthy volunteers recorded with different sensors/lab than CAD patients; long recordings cut into segments |
| f | Shiraz Univ. | 114 | 34 | 5 | |

`master_table.csv` (3,240 rows) has `split` = dev (2,750) / holdout (490). Usable set for Potes = rows with
`has_annotation == 1` (3,153). Raw files and the hand-labelled annotation also exist as
`annotations/springer_alg/training-X-Aut/*_StateAns0.mat` (Springer's algorithm output) and
`annotations/updated/` (new reference + SQI files, readme by Chengyu Liu).

**Traps that explain all results here:**
* **No patient ids** are provided. Random splits put the same person on both sides (leakage).
* **Database identity is easy to read from the features** (96.6% accuracy vs 76.9% for always guessing the biggest).
  Prevalence differs enormously between databases (e 8.5% abnormal, a 71%), so a model learns "which database is this?".
  On a held-out database it predicts the prevalence of the databases it trained on.
* **Potes's 0.86 is in-distribution:** their hidden test set shared databases b-e with training (split by patient); only
  g and i were new. LODO on new databases is a different, much harder test. Liu et al.'s own LODO baseline averaged 0.59.
* Within database `e`, a random split gives AUC 0.998: that is the recording-setup confound, not pathology.

**Potes method (paper facts).** Preprocess: resample 1000 Hz, band-pass 25-400 Hz, spike removal (Schmidt 2010).
Segment with Springer's logistic-regression HSMM. **124 features** = 36 time (mean/SD of RR, S1, S2, systole, diastole
intervals and ratios, amplitude ratios, skewness/kurtosis per state) + 36 frequency (median power in 9 bands
25-45, 45-65, 65-85, 85-105, 105-125, 125-150, 150-200, 200-300, 300-400 Hz x 4 states) + 52 MFCC (13 x 4 states).
**AdaBoost-abstain** (Conroy et al.): decision stumps that may abstain (NaN feature = abstain). **CNN:** per cardiac cycle
(2.5 s, zero-padded, 2500 samples), 4 band-filtered inputs (25-45, 45-80, 80-200, 200-400 Hz), each branch
Conv1D(8, k5)-ReLU-MaxPool2 -> Conv1D(4, k5)-ReLU-MaxPool2 -> Dropout 25%; flatten; MLP 20 ReLU (dropout 50%, L2); sigmoid; Adam,
lr 0.0007, batch 1024, up to 200 epochs, early stopping on loss. Ensemble thresholds tuned to maximise the challenge score.
**Score:** `MAcc = (Se + Sp) / 2`, with "unsure" answers weighted (w = 0.5). Their in-house split was random 80/20 per database.

**Where the paper is silent (my choices, all in config/docstrings):** AdaBoost rounds = 100; CNN early-stopping patience =
15; LODO instead of random splits; no imputation (stumps abstain); unsure recordings kept; CNN validation = random
15% of training **recordings** (cycles of one recording never split); cycle scores aggregated by mean; ensemble thresholds for a
fold tuned on the other databases' out-of-fold scores (slightly optimistic); every database weighted equally when tuning
thresholds; automatic segmentation (the app has no labels) is my own envelope method, not Springer's HSMM.

## 4. Repository map

```
.gitattributes            keeps ml/artifacts/** byte-identical on every OS (-text); *.tflite etc. binary
.gitignore                ignores ml/outputs, data, *.wav/*.npz/*.keras, but allows ml/artifacts/heart_adaboost/**
ARCHITECTURE.md README.md (original plan; partly outdated)
app/                      Flutter (empty; owners Heaven and Sara). assets/models/, lib/, test/, pubspec.yaml
hardware/                 placeholders (Mai and Mariam)
docs/interface_contract.md   THE contract between ML and the app (version 2.1): server API, parameters, golden files
docs/flutter_deployment_proposal.md   on-device options (A server, B hybrid, C full port) and effort
docs/flutter/adaboost_abstain.dart + _test.dart   reference Dart for the stumps (NOT compiled/run)
docs/ml/segmentation_eval_report.txt  result of the auto-segmenter evaluation
docs/ml/CLAUDE_CONTEXT.md  this file
docs/ml/Soloscopy_ML_Guide.pdf  76-page beginner guide: every file and function, the Potes block diagram, results (regenerate if the code changes a lot)
ml/pyproject.toml requirements.txt   `pip install -e ml` makes `import config` etc. work; requirements is a pip freeze
ml/artifacts/heart_adaboost/   THE deployable model: bundle.json, model.json, golden/, flutter/
ml/notebooks/             colab_cnn_lodo.py (train CNN folds in Colab), colab_export_tflite.py (convert), db_shortcut_check.py, preprocessing_check.py
ml/outputs/<dataset>/     git-ignored results (see section 6)
ml/src/config.py          ALL settings (paths, dataset, preprocessing, TRAINING, MLFLOW, SEGMENTATION, DEPLOY)
ml/src/run_train.py       CLI: --stage adaboost | diagnose | cnn-plan | ensemble | holdout | export-model
ml/src/run_segmentation_eval.py   evaluates the auto segmenter vs hand labels / Springer; feature degradation
ml/src/predict.py         wav -> normal / abnormal / unsure (analyse_signal, predict_signal, CnnScorer, golden helpers)
ml/src/serve.py           stdlib HTTP server around predict.py (/health, /predict)
ml/src/data/              data_loader.py (builds master_table), preprocessing.py, segmentation.py (hand/Springer labels -> Cycle),
                          segmentation_auto.py (envelope S1/S2 finder), features.py (124 Potes features), cnn_data.py (4-band cycles -> npz)
ml/src/models/            adaboost_abstain.py, potes_cnn.py (Keras, standalone), ensemble.py (OR rule + threshold tuning), (an empty `model_factory.py` stub may still exist: delete it)
ml/src/evaluation/        model_evaluator.py (metrics, LODO, one-time holdout with lock), segmentation_evaluator.py
ml/src/pipeline/          build_features_table.py (hand cycles), build_auto_features.py (auto cycles), training_pipeline.py (all stages),
                          cnn_colab_hooks.py (fold training helper used in Colab)
ml/src/export/            model_bundle.py, tflite_model.py (run .tflite), tflite_exporter.py (Keras -> TFLite, needs TensorFlow),
                          flutter_export.py (test vectors + stage goldens for the Flutter port)
ml/src/tracking/mlflow_logger.py   optional MLflow (NullLogger by default)
ml/tests/                 pytest, synthetic data only (185 + 12 CNN tests pass in Claude's sandbox; on my Windows machine TensorFlow-dependent tests are skipped; `test_docstrings.py` enforces the docstring rule)
```
Raw data lives in `ml/data/` (NOT in git): `training-a..f/` (wav, `REFERENCE.csv`, `REFERENCE-SQI.csv`, WFDB `.dat/.hea`),
`annotations/hand_corrected/training-X_StateAns/{id}_StateAns.mat`, `annotations/springer_alg/training-X-Aut/{id}_StateAns0.mat`,
`annotations/updated/`. Set `SOLOSCOPY_DATA_DIR` / `SOLOSCOPY_OUTPUT_DIR` / `SOLOSCOPY_DATASET` to relocate.

## 5. Key configuration (`ml/src/config.py`)

`TARGET_SR=1000`, `BANDPASS_HZ=(25,400)`, `NORMALIZATION="iqr"`. `TRAINING`: development groups a,c,d,e,f; holdout b;
AdaBoost 100 rounds; `adaboost_threshold=0.5`; `final_threshold="oof"`; `balance_groups=True`;
**`adaboost_weighting="none"`** (must stay `none`: the deployed model and the holdout test used it; see section 7);
`within_db` 5 folds; CNN: val 15%, mean aggregation, train kwargs (class weighting, lr 7e-4, batch 1024, 200 epochs, patience 15);
`ensemble.grid_step=0.005`; `final_model="ensemble"` (override with `--model adaboost`). `DEPLOY`: bundle name `heart_adaboost`,
`min_duration_s=5`, `unsure_margin=0`, `threshold_source="within_db"`. `SEGMENTATION`: Springer paths, tolerance 0.1 s.
Helpers: `resolve_path(path)` (accepts `data/...` or data-relative or absolute), `output_path(*parts)` (creates the folder).

## 6. Pipeline and commands (repo root, venv active)

Build data (once): `python ml/src/data/data_loader.py` (master table) -> `python ml/src/pipeline/build_features_table.py`
(`features_124.csv`, hand cycles) -> `python ml/src/data/cnn_data.py` (`cnn_cycles.npz`, upload to Colab) ->
`python ml/src/pipeline/build_auto_features.py` (`features_124_auto.csv`, resumable, about 10 min; auto cycles).

Training stages (`RUN` = run folder name under `ml/outputs/physionet2016/runs/`; add `--features-file features_124_auto.csv` for the deployable model):
```
python ml/src/run_train.py --stage adaboost --run-name RUN
python ml/src/run_train.py --stage diagnose --run-name RUN
python ml/src/run_train.py --stage cnn-plan --run-name RUN        (then Colab: ml/notebooks/colab_cnn_lodo.py; copy cnn_cycle_scores.csv to RUN\cnn\)
python ml/src/run_train.py --stage ensemble --run-name RUN
python ml/src/run_train.py --stage holdout --run-name RUN --model adaboost --confirm-final      (ONE TIME ONLY; lock file exists now)
python ml/src/run_train.py --stage export-model --run-name RUN --features-file features_124_auto.csv --golden-wav ml/data/training-a/a0001.wav
```
Other: `python ml/src/run_segmentation_eval.py [--per-db 100|--all]`, `python ml/src/export/flutter_export.py ml/artifacts/heart_adaboost`, `python ml/src/predict.py file.wav`,
`python ml/src/serve.py [--host 0.0.0.0] [--cnn model.tflite]`, `python ml/src/export/tflite_exporter.py --keras X.keras --out Y.tflite --samples cnn_cycles.npz`,
`pytest ml/tests -q`. Each run folder holds `adaboost_lodo_{report.txt,oof.csv,per_fold.csv,summary.csv,pooled.json}`, `adaboost_final_threshold.json`,
`run_settings.json` (records `features_file`), optional `diagnose_*`, `cnn_fold_plan.json`, `cnn/cnn_cycle_scores.csv`, `ensemble_*`, `holdout_*`, `adaboost_final.json`.
The holdout **lock** is `ml/outputs/physionet2016/holdout_lock.json` (per dataset, not per run).

## 7. Results so far (do not contradict without new evidence)

* **LODO (new database), AdaBoost:** hand-label features mean MAcc 0.479 (pooled AUC 0.416); auto-segmented features mean MAcc
  0.432 (pooled AUC 0.404). Chance = 0.5. `equal_database` weighting 0.502 and dropping database e 0.539 (diagnose): marginal.
* **Random split inside databases** (Potes-style, leaky): MAcc 0.62 (0.72 with equal weights); database `e` 0.97.
* **CNN (Colab, LODO):** mean MAcc 0.472 (AUC 0.545); **ensemble** 0.494 (AUC 0.510); AdaBoost 0.509. All at chance. CNN's only good number is database e AUC 0.76.
* **Holdout, database b, one look (2026-12-04, run `AUTO`, AdaBoost-only, auto features, `adaboost_weighting=none`, threshold 0.2705 from `within_db`):**
  n=489, **Se 0.875, Sp 0.200, MAcc 0.537, AUC 0.608, accuracy 0.344** (always-normal baseline accuracy 0.787): 308 of 385 healthy flagged abnormal.
  The ensemble was **never** evaluated on b (the final CNN fold was never trained); the lock is used.
* **Auto segmenter** vs hand labels (`docs/ml/segmentation_eval_report.txt`, 187 development recordings, 40 per database): median S1/S2 start
  detection within 100 ms = 100%; **77.5% of recordings** have both S1 and S2 found at >= 90%; 3.2% get no cycles (96.8% yield usable features);
  frame accuracy 0.875 (S1 F1 0.815, S2 F1 0.757). Auto features vs hand features: power 0.95, MFCC 0.94, time features 0.72 (Spearman).
  Classifier (5-fold random split, optimistic): AUC hand->hand 0.763; hand-trained model on auto features 0.694 (same rows 0.752); retrained
  on auto features 0.699. The evaluation only covers recordings that have hand labels (noisy ones are missing), so real-world yield is lower.
  Heart rates above ~120 bpm may be read as half rate.
* **Conclusion to repeat honestly:** the 124 features + AdaBoost (and the CNN) learn recording-device identity; accuracy on an unseen device is
  near chance. The deployable model is a working **prototype**, not a screening tool.

## 8. Deployment design

* **Bundle** (`ml/artifacts/heart_adaboost/`): `bundle.json` (format 1: feature_names, threshold 0.2705, min_cycles 2, min_duration_s 5,
  unsure_margin, preprocessing, segmentation method `envelope_auto_v1` + settings, model checksum, training info + warning),
  `model.json` (bias, probability_scale, n_features, stumps `{feature, threshold, alpha}`; vote `+alpha` if `x >= threshold` else `-alpha`, NaN abstains;
  probability = sigmoid(scale x total)), `golden/` (golden.wav = 20 s of a0001 + expected.json: abnormal, score 0.7806984, 20 cycles, 61.6 bpm), `flutter/` (model.json copy, 68 test vectors, stage goldens).
* **Checksum rule:** `model_sha256` is computed on the file **with line endings normalised** (legacy Windows-made bundles recorded the CRLF hash and are still accepted).
  All files are written with `\n`. (A real bug: Windows CRLF checksums failed to verify after git on Mac/Linux.)
* **Prediction rules (`predict.py`):** unsure when the recording is < 5 s, or fewer than 2 complete cycles are found, or (no CNN) score within `unsure_margin` of the threshold.
  Optional CNN branch: abnormal if AdaBoost score > threshold OR mean CNN cycle probability > CNN threshold.
* **Server (`serve.py`):** stdlib `ThreadingHTTPServer`, `GET /health`, `POST /predict` (raw `.wav` bytes in the body, 30 MB limit, JSON answer with
  `label, score, threshold, reason, n_cycles, heart_rate_bpm, duration_s, cnn_score`; errors 400/404/405/411/413/500). No auth, no TLS. Android emulator URL `10.0.2.2:8000`.
* **TFLite:** CNN input `(1, 4, 2500)` float32 (one cycle), output `(1, 1)`. Converted from the real Colab model: 801 KB (float32, max diff 3e-6), 414 KB float16, 218 KB 8-bit.
  Conversion needs full TensorFlow (not available for Python 3.14 on Windows -> use Colab, `colab_export_tflite.py`); running needs only `ai-edge-litert`.
* **Flutter:** recommended = call the server. On-device needs ports of 6 more steps; see `docs/flutter_deployment_proposal.md`.

## 9. Engineering conventions

* Python: `from __future__ import annotations`, type hints, **Google-style docstrings with Args/Returns/Raises** on every public function, `__all__`,
  clear error messages that say how to fix the problem, deterministic seeds, constants documented with where the number comes from.
* Library modules never print/plot; entry scripts (`run_*.py`, `serve.py`, `predict.py` main, builders) may print. Heavy imports (TensorFlow, MLflow) are lazy.
* Config-only settings; stages read/write through `config.output_path`. Files in `ml/data` are read-only.
* Tests: `ml/tests`, pytest, synthetic data only, must not depend on current config values (copy `cfg.TRAINING` and override), skip cleanly when TensorFlow/litert are missing.
* **Holdout discipline:** never score, plot, inspect or tune on database `b`; the lock stops a second look; no model selection after seeing b. `--include-holdout`
  (export-model) is only allowed once the lock exists.
* Git: bundle files are `-text` (via `.gitattributes`); do not rewrite `ml/artifacts/heart_adaboost` unless I ask (it is the tested model).

## 9a. DOCSTRINGS ARE MANDATORY (read this before writing any code)

**Every module, every class and every function you create or edit gets a docstring. Every one. No exceptions and no "too small to document".**
That includes private helpers (`_name`), nested functions and closures, `__init__` and other dunder methods, properties, `main()`, pytest fixtures, test
classes and **every test function**. (An audit on 2026-12-20 found 288 definitions without one; they were all fixed, and `ml/tests/test_docstrings.py` now fails
if any module/class/function in `ml/src`, `ml/tests` or `ml/notebooks` lacks a docstring. Colab scripts `colab_*.py` are exempt.)

How to write them (the reader is a beginner who must learn from the code):
* **Module:** first thing in the file. What the file is for, in plain words; how to run it (command from the repo root) or how to import it; which paper/step it
  implements (Potes Fig. 1 block, Liu et al. section); what it reads and writes; **choices you made where the paper is silent**, and why.
* **Class:** what it represents; its attributes; the idea behind its design.
* **Function/method:** Google style. An imperative one-line summary, a blank line, then `Args:` (meaning, units, array shapes such as `(n_cycles, 4, 2500)`,
  label convention 0 = normal / 1 = abnormal), `Returns:`, `Raises:` (when and why). Add a short "why" sentence when the reason is not obvious
  (for example "AdaBoost abstains on NaN instead of imputing, as in Potes").
* **Test function:** one sentence stating the behaviour it protects ("Checks that thresholds are tuned without the held-out database"). **Test class:** what area it covers.
* **Trivial code still gets a docstring** (a one-line sentence is fine for a getter or a nested helper).
* **Keep them true:** when you change behaviour, change the docstring in the same edit. A stale docstring is a bug.

Template:
```python
def aggregate_cycle_scores(scores: np.ndarray, ids: np.ndarray, method: str = "mean") -> pd.Series:
    """Combines the CNN probabilities of the cycles of each recording into one score.

    The CNN judges one cardiac cycle at a time; the decision is per recording, so the cycle
    probabilities must be combined. Potes does not say how; ``mean`` is my choice.

    Args:
        scores: ``(n_cycles,)`` abnormal-probabilities, one per cycle.
        ids: ``(n_cycles,)`` recording id of each cycle.
        method: ``mean``, ``median``, ``max`` or ``fraction``.

    Returns:
        One score per recording, indexed by recording id.

    Raises:
        ValueError: If ``method`` is unknown or the arrays differ in length.
    """
```
**Before delivering, run `pytest ml/tests/test_docstrings.py -q`** (it runs with the whole suite) and fix every name it lists. If you add Python files outside
`ml/src`, `ml/tests`, `ml/notebooks`, check them yourself with the same rule.

## 10. How to deliver work (follow every time)

1. Work in your sandbox on a **copy of the uploaded repo**; make the change; run `pytest ml/tests -q` (and real-data checks when I attached data/outputs).
2. Save **every new or changed file under `/mnt/user-data/outputs/` using its repo-relative path**, call `present_files`, and finish with a **placement table**
   (path, new/replace). Also give one overlay zip when more than ~4 files changed.
3. Report: what changed, what you ran and the result, **what you could not test**, any decision you made where the paper or I was silent.
4. Never put files in the reply body that I must copy by hand unless they are 10 lines or fewer.

## 11. Your sandbox (observed behaviour)

Python 3.12 (mine is 3.14). Packages installable from PyPI; `github.com` reachable (clone my repo: `git clone --depth 1 https://github.com/Frafeer/Soloscopy-A-Wireless-AI-Assisted-Digital-Stethoscope.git`);
Hugging Face and Google storage are blocked (so no Dart SDK, no HF models; Whisper models for audio can be fetched as `sherpa-onnx` release assets from GitHub).
`/home/claude` can be **wiped between turns**: re-clone or re-unzip; `/mnt/user-data/outputs` persists. **Background processes die when a command returns**: run long jobs in
the foreground in chunks of < 290 s (the builders are resumable). TensorFlow (`tensorflow-cpu`), `ai-edge-litert`, `librosa`, `mlflow`, `pytest` were installable. ffmpeg exists.

## 12. State at 2026-12-20 and open items

**Done:** data tables, preprocessing, features (hand and auto), AdaBoost-abstain, CNN + Colab LODO, ensemble, evaluator, training pipeline, diagnosis, auto
segmenter + evaluation, bundle + HTTP server + `predict.py`, TFLite exporter (tested on the real model), Flutter test vectors, interface contract v2.1, holdout test
(AdaBoost-only, 2026-12-04), repo cleanup (the temporary `.pkl` deployment was removed), docstring audit + `test_docstrings.py`, the beginner PDF guide
`docs/ml/Soloscopy_ML_Guide.pdf`. The `.pkl` exam deployment and the professor's requirements are **discarded**: do not mention or rebuild them.
**Not done / pending:**
1. `docs/ml/` report material from `ARCHITECTURE.md` (Dataset Understanding, Preprocessing Design, Evaluation Methodology) is not written (the PDF guide covers much of it).
2. Lung model: not started (ARCHITECTURE lists it). Ask me before assuming it is in scope.
3. Dart code is unverified; Heaven and Sara must run `docs/flutter/adaboost_abstain_test.dart`. The app side (`app/`) is empty.
4. Ensemble/CNN never tested on b; CNN final fold never trained (`cnn-plan --with-final`). Not recommended unless a better CNN appears.
5. Ideas not tried to reduce the device shortcut (development data only): per-recording/per-device feature standardisation, device-style augmentation, fewer
   spectral-level features, domain-adversarial training. Any new model cannot be tested on `b` again; I would have to accept that.
6. `ARCHITECTURE.md` still describes the original plan; update it when I ask.
7. Maybe: `requirements.txt` refresh with `pip freeze` after installing anything new.

## 13. At the end of a chat

When I say "wrap up", give me: (a) the list of files changed with paths, (b) a replacement for section 12 above (new state, 15 lines max),
(c) any new pitfall for section 14. I will paste them into this file.

## 14. Pitfalls already hit (do not repeat)

* Told me the holdout was ready when the stage still failed; always check the log text.
* Docstrings were skipped on small helpers, `__init__` methods and tests (288 missing); now enforced by `test_docstrings.py`.
* A docstring inserted between a decorator and its function is a syntax error (it happened once, with a script): insert above the decorator, then parse the result.
* `Path.write_text` writes `\r\n` on Windows -> checksums and byte-for-byte files differ across machines. Use `write_text_lf`.
* `epochs=` passed to `train_model` was silently ignored (the argument is `max_epochs`); a "smoke" run was a full run.
* A `RUN` placeholder in a command: use the real run name (`ls ml\outputs\physionet2016\runs`).
* Pasting config blocks inside the wrong dict broke nothing but confused me; edit config as a whole file.
* Changing `adaboost_weighting` after the holdout would have deployed an untested model.
* Octave error in the autocorrelation (picked S1-S2 spacing as heart period); fixed with an octave check restricted to cycle lags < 0.5 s.
* Rejected oversized uploads (413) must drain the body or clients see "broken pipe".
* Random within-database scores (esp. database e) look excellent and mean nothing for new devices.
* Windows TensorFlow wheels do not exist for Python 3.14: convert in Colab.
* `.gitignore` ignores `*.wav`, `*.keras`, `*.npz`: the bundle needs explicit exceptions (present now).
