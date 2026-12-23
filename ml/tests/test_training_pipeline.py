"""Tests for pipeline.training_pipeline, run_train and tracking.mlflow_logger.

All data is synthetic. Run from the repository root::

    pytest ml/tests/test_training_pipeline.py -q
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

import config as cfg
import run_train
from evaluation.model_evaluator import HoldoutAlreadyUsed
from pipeline import training_pipeline as tp
from tracking.mlflow_logger import (MlflowLogger, NullLogger, clean_metrics, flatten_params,
                                    make_logger)

SPEC = {"a": (90, .6), "b": (60, .2), "c": (30, .5), "d": (40, .5), "e": (150, .1),
        "f": (60, .3)}
N_FEATURES = 12


def make_table(seed: int = 0, names=None) -> pd.DataFrame:
    """Synthetic feature table: 2 informative features, some NaN, 6 databases."""
    rng = np.random.default_rng(seed)
    names = names or [f"f{i}" for i in range(N_FEATURES)]
    rows = []
    for g, (n, prevalence) in SPEC.items():
        y = (rng.random(n) < prevalence).astype(int)
        y[:2], y[2:4] = 1, 0                                  # both classes always present
        X = rng.normal(size=(n, len(names)))
        X[:, 0] += 1.5 * y
        X[:, 1] -= 1.0 * y
        X[rng.random(X.shape) < 0.05] = np.nan
        frame = pd.DataFrame(X, columns=names)
        frame.insert(0, "n_cycles", 10)
        frame.insert(0, "sqi_flag", 1)
        frame.insert(0, "label", y)
        frame.insert(0, "sub_db", g)
        frame.insert(0, "recording_id", [f"{g}{i:04d}" for i in range(n)])
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


@pytest.fixture()
def settings():
    """Fixture: settings."""
    s = copy.deepcopy(cfg.TRAINING)
    s["adaboost"]["n_estimators"] = 15
    s["ensemble"]["grid_step"] = 0.05
    s["cnn"]["val_fraction"] = 0.2
    return s


@pytest.fixture()
def data(tmp_path, settings):
    """Fixture: data."""
    path = tmp_path / "features.csv"
    make_table().to_csv(path, index=False)
    return tp.load_feature_table(path, settings["development_groups"], settings["holdout_group"])


def fake_cycle_scores(plan, table, fold_names, seed=1, quality=0.3) -> pd.DataFrame:
    """Per-cycle CNN probabilities (3 cycles per test recording)."""
    rng = np.random.default_rng(seed)
    label = table.set_index("recording_id")["label"]
    parts = []
    for fold in plan["folds"]:
        if fold["name"] not in fold_names:
            continue
        ids = np.repeat(fold["test_ids"], 3)
        y = label.reindex(ids).to_numpy()
        score = np.clip(0.35 + quality * y + rng.normal(0, 0.15, len(ids)), 0, 1)
        parts.append(pd.DataFrame({"recording_id": ids, "fold": fold["name"], "score": score}))
    return pd.concat(parts, ignore_index=True)


def write_npz(path, table):
    """Helper: write npz."""
    ids = np.repeat(table["recording_id"].to_numpy(dtype=str), 2)
    np.savez(path, recording_id=ids, sub_db=np.repeat(table["sub_db"].to_numpy(dtype=str), 2),
             y=np.repeat(table["label"].to_numpy(), 2).astype(np.int8))


# --------------------------------------------------------------------- loading
class TestLoad:
    """Tests for load."""
    def test_loads_and_summarises(self, data):
        """Checks that loads and summarises."""
        assert data.X.shape == (len(data.y), N_FEATURES)
        assert data.summary()["per_database"]["a"]["n"] == 90
        assert data.X.isna().any().any()              # NaN is kept, not imputed

    def test_rejects_infinite_values(self, tmp_path, settings):
        """Checks that rejects infinite values."""
        t = make_table()
        t.loc[0, "f3"] = np.inf
        t.to_csv(tmp_path / "f.csv", index=False)
        with pytest.raises(ValueError, match="infinite"):
            tp.load_feature_table(tmp_path / "f.csv", settings["development_groups"], "b")

    def test_rejects_duplicate_ids_and_missing_database(self, tmp_path, settings):
        """Checks that rejects duplicate ids and missing database."""
        t = make_table()
        t.loc[1, "recording_id"] = t.loc[0, "recording_id"]
        t.to_csv(tmp_path / "f.csv", index=False)
        with pytest.raises(ValueError, match="more than once"):
            tp.load_feature_table(tmp_path / "f.csv", settings["development_groups"], "b")
        make_table()[lambda d: d["sub_db"] != "c"].to_csv(tmp_path / "g.csv", index=False)
        with pytest.raises(ValueError, match="no recordings"):
            tp.load_feature_table(tmp_path / "g.csv", settings["development_groups"], "b")

    def test_exclude_unsure(self, tmp_path, settings):
        """Checks that exclude unsure."""
        t = make_table()
        t.loc[:9, "sqi_flag"] = 0
        t.to_csv(tmp_path / "f.csv", index=False)
        d = tp.load_feature_table(tmp_path / "f.csv", settings["development_groups"], "b",
                                  exclude_unsure=True)
        assert len(d.y) == len(t) - 10

    def test_missing_file_message(self, tmp_path, settings):
        """Checks that missing file message."""
        with pytest.raises(FileNotFoundError, match="build_features_table"):
            tp.load_feature_table(tmp_path / "nope.csv", settings["development_groups"], "b")


# ----------------------------------------------------------------- AdaBoost stage
class TestAdaBoostStage:
    """Tests for ada boost stage."""
    def test_files_and_no_holdout_in_oof(self, data, settings, tmp_path):
        """Checks that files and no holdout in oof."""
        out = tp.run_adaboost_stage(data, settings, tmp_path / "run", verbose=False)
        run = tmp_path / "run"
        for name in (tp.ADABOOST_OOF, tp.ADABOOST_FINAL, "adaboost_lodo_per_fold.csv",
                     "adaboost_lodo_summary.csv", "adaboost_lodo_report.txt", "run_settings.json"):
            assert (run / name).exists(), name
        oof = pd.read_csv(run / tp.ADABOOST_OOF)
        assert set(oof["held_out"]) == set("acdef")            # b never appears
        assert not oof["recording_id"].str.startswith("b").any()
        assert len(oof) == int((data.groups != "b").sum())
        assert out["result"].pooled["roc_auc"] > 0.7           # features are informative

    def test_final_threshold_from_oof_or_fixed(self, data, settings, tmp_path):
        """Checks that final threshold from oof or fixed."""
        out = tp.run_adaboost_stage(data, settings, tmp_path / "r1", verbose=False)
        fixed = copy.deepcopy(settings)
        fixed["final_threshold"] = 0.4
        assert tp.choose_final_threshold(out["result"].oof, fixed) == 0.4
        assert 0.0 <= out["final_threshold"] <= 1.0
        bad = copy.deepcopy(settings)
        bad["final_threshold"] = "median"
        with pytest.raises(ValueError):
            tp.choose_final_threshold(out["result"].oof, bad)

    def test_inner_lodo_option_runs(self, data, settings, tmp_path):
        """Checks that inner lodo option runs."""
        s = copy.deepcopy(settings)
        s["adaboost_threshold"] = "inner_lodo"
        s["adaboost"]["n_estimators"] = 5
        out = tp.run_adaboost_stage(data, s, tmp_path / "r", verbose=False)
        assert out["result"].per_fold["threshold"].nunique() >= 1

    def test_bad_threshold_option(self, data, settings):
        """Checks that bad threshold option."""
        s = copy.deepcopy(settings)
        s["adaboost_threshold"] = "best"
        with pytest.raises(ValueError):
            tp.run_adaboost_lodo(data, s, verbose=False)

    def test_holdout_labels_do_not_change_lodo(self, tmp_path, settings):
        """Flipping every holdout label must leave the development results unchanged."""
        t1, t2 = make_table(), make_table()
        t2.loc[t2["sub_db"] == "b", "label"] = 1 - t2.loc[t2["sub_db"] == "b", "label"]
        res = []
        for i, t in enumerate((t1, t2)):
            p = tmp_path / f"f{i}.csv"
            t.to_csv(p, index=False)
            d = tp.load_feature_table(p, settings["development_groups"], "b")
            res.append(tp.run_adaboost_lodo(d, settings, verbose=False).oof["score"].to_numpy())
        np.testing.assert_array_equal(res[0], res[1])


# --------------------------------------------------------------------- CNN plan
class TestCnnPlan:
    """Tests for cnn plan."""
    @pytest.fixture()
    def recordings(self):
        """Fixture: recordings."""
        t = make_table()
        return t.rename(columns={"label": "y"})[["recording_id", "sub_db", "y"]]

    def test_folds_are_disjoint_and_hold_out_correctly(self, recordings, settings):
        """Checks that folds are disjoint and hold out correctly."""
        plan = tp.make_cnn_fold_plan(recordings, settings)
        assert [f["name"] for f in plan["folds"]] == [f"lodo_{g}" for g in "acdef"]
        db = recordings.set_index("recording_id")["sub_db"]
        for fold in plan["folds"]:
            tr, va, te = map(set, (fold["train_ids"], fold["val_ids"], fold["test_ids"]))
            assert not (tr & va) and not (tr & te) and not (va & te)
            assert set(db[list(te)]) == {fold["held_out"]}
            assert fold["held_out"] not in set(db[list(tr | va)])
            assert "b" not in set(db[list(tr | va | te)])         # holdout invisible
            assert len(tr | va) == int(recordings["sub_db"].isin(fold["train_groups"]).sum())

    def test_validation_has_both_classes_and_is_reproducible(self, recordings, settings):
        """Checks that validation has both classes and is reproducible."""
        p1 = tp.make_cnn_fold_plan(recordings, settings)
        p2 = tp.make_cnn_fold_plan(recordings, settings)
        assert p1 == p2
        y = recordings.set_index("recording_id")["y"]
        for fold in p1["folds"]:
            assert y[fold["val_ids"]].nunique() == 2

    def test_final_fold_only_on_request(self, recordings, settings):
        """Checks that final fold only on request."""
        assert "final" not in [f["name"] for f in tp.make_cnn_fold_plan(recordings, settings)["folds"]]
        plan = tp.make_cnn_fold_plan(recordings, settings, include_final=True)
        final = plan["folds"][-1]
        db = recordings.set_index("recording_id")["sub_db"]
        assert final["name"] == "final" and set(db[final["test_ids"]]) == {"b"}
        assert "b" not in set(db[final["train_ids"] + final["val_ids"]])

    def test_npz_listing_and_json_roundtrip(self, recordings, settings, tmp_path):
        """Checks that npz listing and json roundtrip."""
        t = make_table()
        write_npz(tmp_path / "c.npz", t)
        rec = tp.cnn_recordings_from_npz(tmp_path / "c.npz")
        assert len(rec) == len(t) and (rec["n_cycles"] == 2).all()
        plan = tp.make_cnn_fold_plan(rec, settings)
        tp.save_cnn_fold_plan(plan, tmp_path / "plan.json")
        assert tp.read_json(tmp_path / "plan.json")["train_kwargs"]["patience"] == 15

    def test_missing_database_raises(self, recordings, settings):
        """Checks that missing database raises."""
        with pytest.raises(ValueError, match="no CNN recordings"):
            tp.make_cnn_fold_plan(recordings[recordings["sub_db"] != "d"], settings)


# ------------------------------------------------------------------- CNN scores
class TestCnnScores:
    """Tests for cnn scores."""
    @pytest.fixture()
    def plan(self, settings):
        """Fixture: plan."""
        t = make_table()
        return tp.make_cnn_fold_plan(t.rename(columns={"label": "y"}), settings)

    def test_aggregation_to_recording_level(self, plan, settings, tmp_path):
        """Checks that aggregation to recording level."""
        raw = fake_cycle_scores(plan, make_table(), [f["name"] for f in plan["folds"]])
        raw.to_csv(tmp_path / "s.csv", index=False)
        out = tp.load_cnn_scores(tmp_path / "s.csv", plan, settings)
        assert len(out) == sum(len(f["test_ids"]) for f in plan["folds"])
        rid = raw["recording_id"].iloc[0]
        assert out.set_index("recording_id").loc[rid, "cnn_score"] == pytest.approx(
            raw[raw["recording_id"] == rid]["score"].mean())
        s = copy.deepcopy(settings)
        s["cnn"]["aggregation"] = "max"
        out_max = tp.load_cnn_scores(tmp_path / "s.csv", plan, s)
        assert (out_max["cnn_score"].to_numpy() >= out["cnn_score"].to_numpy() - 1e-12).all()

    def test_detects_missing_extra_and_bad_values(self, plan, settings, tmp_path):
        """Checks that detects missing extra and bad values."""
        raw = fake_cycle_scores(plan, make_table(), ["lodo_a", "lodo_c"])
        drop = raw[raw["recording_id"] != raw["recording_id"].iloc[0]]
        drop.to_csv(tmp_path / "m.csv", index=False)
        with pytest.raises(ValueError, match="no CNN score"):
            tp.load_cnn_scores(tmp_path / "m.csv", plan, settings)
        wrong = raw.copy()
        wrong.loc[wrong["fold"] == "lodo_a", "fold"] = "lodo_c"
        wrong.to_csv(tmp_path / "w.csv", index=False)
        with pytest.raises(ValueError, match="not in its test set"):
            tp.load_cnn_scores(tmp_path / "w.csv", plan, settings)
        bad = raw.copy()
        bad.loc[0, "score"] = 1.5
        bad.to_csv(tmp_path / "b.csv", index=False)
        with pytest.raises(ValueError, match="probabilities"):
            tp.load_cnn_scores(tmp_path / "b.csv", plan, settings)
        with pytest.raises(FileNotFoundError, match="Colab"):
            tp.load_cnn_scores(tmp_path / "none.csv", plan, settings)


# ---------------------------------------------------------------------- ensemble
class TestEnsemble:
    """Tests for ensemble."""
    def _prepare(self, data, settings, tmp_path, drop_some=False):
        """Helper: prepare."""
        run = tmp_path / "run"
        out = tp.run_adaboost_stage(data, settings, run, verbose=False)
        table = make_table()
        plan = tp.make_cnn_fold_plan(table.rename(columns={"label": "y"}), settings)
        raw = fake_cycle_scores(plan, table, [f["name"] for f in plan["folds"]])
        raw.to_csv(tmp_path / "s.csv", index=False)
        scores = tp.load_cnn_scores(tmp_path / "s.csv", plan, settings)
        if drop_some:
            scores = scores.iloc[5:]
        return run, out, scores

    def test_stage_outputs_and_or_rule(self, data, settings, tmp_path):
        """Checks that stage outputs and or rule."""
        run, out, scores = self._prepare(data, settings, tmp_path)
        res = tp.run_ensemble_stage(out["result"].oof, scores, settings, run)
        assert (run / tp.ENSEMBLE_FINAL).exists() and (run / "ensemble_lodo_report.txt").exists()
        assert set(res.per_fold["model"]) == {"ensemble", "adaboost", "cnn"}
        assert res.n_missing_cnn == 0
        # the margin prediction equals the OR rule with the thresholds of each fold
        pf = res.per_fold[res.per_fold["model"] == "ensemble"].set_index("held_out")
        for g in "acdef":
            part = res.oof[res.oof["held_out"] == g]
            ta, tc = pf.loc[g, "thr_abn"], pf.loc[g, "thr_cnn"]
            expected = ((part["abn"] > ta) | (part["cnn"] > tc)).astype(int)
            assert (part["prediction"].to_numpy() == expected.to_numpy()).all()
        assert res.summary.loc["ensemble", "mean_macc"] > 0.55

    def test_fold_thresholds_ignore_held_out_labels(self, data, settings, tmp_path):
        """Thresholds of fold g are tuned without database g: flip its labels, same thresholds."""
        run, out, scores = self._prepare(data, settings, tmp_path)
        base = tp.run_ensemble_lodo(out["result"].oof, scores, settings)
        flipped = out["result"].oof.copy()
        m = flipped["held_out"] == "e"
        flipped.loc[m, "y"] = 1 - flipped.loc[m, "y"]
        alt = tp.run_ensemble_lodo(flipped, scores, settings)
        pick = lambda r: r.per_fold[(r.per_fold["held_out"] == "e") & (r.per_fold["model"] == "ensemble")][["thr_abn", "thr_cnn"]].to_numpy()
        np.testing.assert_array_equal(pick(base), pick(alt))

    def test_missing_cnn_scores_are_zero_and_counted(self, data, settings, tmp_path):
        """Checks that missing cnn scores are zero and counted."""
        run, out, scores = self._prepare(data, settings, tmp_path, drop_some=True)
        res = tp.run_ensemble_lodo(out["result"].oof, scores, settings)
        assert res.n_missing_cnn == 5
        assert (res.oof.loc[res.oof["cnn_missing"], "cnn"] == 0).all()

    def test_database_mismatch_raises(self, data, settings, tmp_path):
        """Checks that database mismatch raises."""
        run, out, scores = self._prepare(data, settings, tmp_path)
        scores = scores.copy()
        scores.loc[scores.index[0], "held_out"] = "zzz"
        with pytest.raises(ValueError, match="different databases"):
            tp.run_ensemble_lodo(out["result"].oof, scores, settings)


# ----------------------------------------------------------------------- holdout
class TestHoldout:
    """Tests for holdout."""
    def _full_run(self, data, settings, tmp_path):
        """Helper: full run."""
        run = tmp_path / "run"
        out = tp.run_adaboost_stage(data, settings, run, verbose=False)
        table = make_table()
        plan = tp.make_cnn_fold_plan(table.rename(columns={"label": "y"}), settings,
                                     include_final=True)
        raw = fake_cycle_scores(plan, table, [f["name"] for f in plan["folds"]])
        raw.to_csv(tmp_path / "s.csv", index=False)
        lodo = tp.load_cnn_scores(tmp_path / "s.csv", plan, settings)
        tp.run_ensemble_stage(out["result"].oof, lodo, settings, run)
        final = tp.load_cnn_scores(tmp_path / "s.csv", plan, settings, ["final"])
        return run, final

    def test_adaboost_holdout_uses_frozen_threshold_and_locks(self, data, settings, tmp_path):
        """Checks that adaboost holdout uses frozen threshold and locks."""
        run = tmp_path / "run"
        out = tp.run_adaboost_stage(data, settings, run, verbose=False)
        lock = tmp_path / "lock.json"
        res = tp.run_holdout_stage(data, settings, run, lock, "adaboost")
        assert res["result"].threshold == pytest.approx(out["final_threshold"])
        assert res["result"].metrics["n"] == int((data.groups == "b").sum())
        assert lock.exists() and (run / "holdout_report.txt").exists()
        assert (run / "adaboost_final.json").exists()
        with pytest.raises(HoldoutAlreadyUsed):
            tp.run_holdout_stage(data, settings, run, lock, "adaboost")

    def test_ensemble_holdout_reports_all_models(self, data, settings, tmp_path):
        """Checks that ensemble holdout reports all models."""
        run, final = self._full_run(data, settings, tmp_path)
        res = tp.run_holdout_stage(data, settings, run, tmp_path / "lock.json", "ensemble", final)
        assert list(res["extra"]["model"]) == ["ensemble (OR rule)", "adaboost alone", "cnn alone"]
        pred = pd.read_csv(run / "holdout_predictions.csv")
        thr = tp.read_json(run / tp.ENSEMBLE_FINAL)
        expected = ((pred["abn_score"] > thr["thr_abn"]) | (pred["cnn_score"] > thr["thr_cnn"]))
        assert (pred["prediction"].to_numpy() == expected.astype(int).to_numpy()).all()
        assert res["result"].metrics["se"] >= 0

    def test_holdout_needs_earlier_stages(self, data, settings, tmp_path):
        """Checks that holdout needs earlier stages."""
        with pytest.raises(FileNotFoundError):
            tp.run_holdout_stage(data, settings, tmp_path / "empty", tmp_path / "l.json",
                                 "adaboost")
        with pytest.raises(ValueError, match="CNN"):
            tp.run_holdout_stage(data, settings, tmp_path / "empty", tmp_path / "l.json",
                                 "ensemble")
        with pytest.raises(ValueError):
            tp.run_holdout_stage(data, settings, tmp_path, tmp_path / "l.json", "svm")

    def test_dev_results_independent_of_holdout_labels_in_final_model(self, tmp_path, settings):
        """The final AdaBoost is trained without b: flipping b's labels leaves its stumps equal."""
        models = []
        for i, flip in enumerate((False, True)):
            t = make_table()
            if flip:
                m = t["sub_db"] == "b"
                t.loc[m, "label"] = 1 - t.loc[m, "label"]
            p = tmp_path / f"f{i}.csv"
            t.to_csv(p, index=False)
            d = tp.load_feature_table(p, settings["development_groups"], "b")
            run = tmp_path / f"run{i}"
            tp.run_adaboost_stage(d, settings, run, verbose=False)
            tp.run_holdout_stage(d, settings, run, tmp_path / f"lock{i}.json", "adaboost")
            models.append(tp.read_json(run / "adaboost_final.json")["model"])
        assert models[0] == models[1]


# ------------------------------------------------------------------------ MLflow
class TestLogger:
    """Tests for logger."""
    def test_helpers(self):
        """Checks that helpers."""
        assert flatten_params({"a": {"b": 1}, "c": [1, 2]}) == {"a.b": "1", "c": "[1, 2]"}
        assert clean_metrics({"x": 1, "y": float("nan"), "z": "t", "w": np.float32(2)}) \
            == {"x": 1.0, "w": 2.0}

    def test_off_means_null_logger(self):
        """Checks that off means null logger."""
        with make_logger({"enabled": False}, "r") as logger:
            logger.log_params({"a": 1})
            logger.log_metrics({"m": 1})
        assert isinstance(make_logger({"enabled": False}), NullLogger)
        assert not isinstance(make_logger({"enabled": False}), MlflowLogger)

    def test_mlflow_roundtrip(self, tmp_path, data, settings):
        """Checks that mlflow roundtrip."""
        mlflow = pytest.importorskip("mlflow")
        uri = "sqlite:///" + (tmp_path / "m.db").as_posix()
        settings_ml = {"enabled": True, "experiment": "t", "tracking_uri": uri,
                       "artifact_root": (tmp_path / "art").as_uri()}
        with make_logger(settings_ml, "r") as lg:
            tp.run_adaboost_stage(data, settings, tmp_path / "run", lg, verbose=False)
            lg.log_artifacts(tmp_path / "run")
        runs = mlflow.search_runs(experiment_names=["t"])
        assert len(runs) == 1
        assert "metrics.adaboost.lodo.mean.macc" in runs.columns
        assert runs["status"].iloc[0] == "FINISHED"

    def test_missing_mlflow_gives_clear_error(self, monkeypatch):
        """Checks that missing mlflow gives clear error."""
        import builtins
        real = builtins.__import__

        def fake(name, *a, **k):
            """Helper: fake."""
            if name == "mlflow":
                raise ImportError("no")
            return real(name, *a, **k)
        monkeypatch.setattr(builtins, "__import__", fake)
        with pytest.raises(ImportError, match="pip install mlflow"):
            MlflowLogger("x")


# ------------------------------------------------------------------- run_train CLI
class TestRunTrain:
    """Tests for run train."""
    @pytest.fixture()
    def workspace(self, tmp_path, monkeypatch):
        """Fixture: workspace."""
        from data.features import FEATURE_NAMES
        out = tmp_path / "outputs"
        monkeypatch.setattr(cfg, "OUTPUT_DIR", out)
        t = make_table(names=list(FEATURE_NAMES))
        out.mkdir(parents=True)
        t.to_csv(out / cfg.TRAINING["features_file"], index=False)
        write_npz(out / cfg.TRAINING["cnn_cycles_file"], t)
        small = copy.deepcopy(cfg.TRAINING)
        small["adaboost"]["n_estimators"] = 10
        small["ensemble"]["grid_step"] = 0.05
        small["cnn"]["val_fraction"] = 0.2
        monkeypatch.setattr(cfg, "TRAINING", small)
        return out, t

    def test_full_workflow(self, workspace, capsys):
        """Checks that full workflow."""
        out, table = workspace
        assert run_train.main(["--stage", "adaboost", "--run-name", "T", "--quiet"]) == 0
        run = out / "runs" / "T"
        assert (run / tp.ADABOOST_OOF).exists()

        assert run_train.main(["--stage", "cnn-plan", "--run-name", "T", "--with-final"]) == 0
        plan = tp.read_json(run / tp.CNN_PLAN)
        raw = fake_cycle_scores(plan, table, [f["name"] for f in plan["folds"]])
        (run / "cnn").mkdir()
        raw.to_csv(run / "cnn" / cfg.TRAINING["cnn"]["scores_file"], index=False)

        assert run_train.main(["--stage", "ensemble", "--run-name", "T"]) == 0
        assert (run / tp.ENSEMBLE_FINAL).exists()

        assert run_train.main(["--stage", "holdout", "--run-name", "T"]) == 2     # no confirm
        assert not (out / "holdout_lock.json").exists()
        assert run_train.main(["--stage", "holdout", "--run-name", "T", "--confirm-final"]) == 0
        assert (out / "holdout_lock.json").exists()
        # a NEW run name cannot bypass the lock
        assert run_train.main(["--stage", "adaboost", "--run-name", "T2", "--quiet"]) == 0
        assert run_train.main(["--stage", "holdout", "--run-name", "T2", "--confirm-final",
                               "--model", "adaboost"]) == 3
        assert "already evaluated" in capsys.readouterr().out

    def test_bad_usage(self, workspace):
        """Checks that bad usage."""
        assert run_train.main(["--stage", "ensemble"]) == 2                      # no run name
        assert run_train.main(["--stage", "ensemble", "--run-name", "nope"]) == 2
        run_train.main(["--stage", "adaboost", "--run-name", "T", "--quiet"])
        assert run_train.main(["--stage", "ensemble", "--run-name", "T"]) == 2   # no plan yet


# --------------------------------------------------------------- Colab hooks
class TestColabHooks:
    """Tests for colab hooks."""
    @pytest.fixture()
    def world(self, settings):
        """Fixture: world."""
        from pipeline import cnn_colab_hooks as hooks
        t = make_table()
        plan = tp.make_cnn_fold_plan(t.rename(columns={"label": "y"}), settings,
                                     include_final=True)
        rid = np.repeat(t["recording_id"].to_numpy(dtype=str), 3)
        y = np.repeat(t["label"].to_numpy(), 3)
        rng = np.random.default_rng(0)
        x = rng.normal(size=(len(rid), 2, 4)).astype(np.float32)
        x[:, 0, 0] += 2.0 * y                                   # learnable signal

        calls = {}

        def train_fn(xt, yt, xv, yv, **kw):
            """Helper: train fn."""
            calls.update(n_train=len(xt), n_val=len(xv), kw=kw, ytrain=yt)
            class H:
                """A fake Keras history object."""

                history = {"loss": [1, .5, .4], "val_loss": [1, .6, .7]}
            return (float(xt[yt == 1][:, 0, 0].mean() + xt[yt == 0][:, 0, 0].mean()) / 2), H()

        def predict_fn(model, xs):
            """Helper: predict fn."""
            return 1 / (1 + np.exp(-(xs[:, 0, 0] - model)))
        return hooks, plan, x, y, rid, train_fn, predict_fn, calls

    def test_fold_scores_only_test_recordings_and_trains_without_them(self, world):
        """Checks that fold scores only test recordings and trains without them."""
        hooks, plan, x, y, rid, train_fn, predict_fn, calls = world
        fold = plan["folds"][0]
        scores, info = hooks.run_cnn_fold(fold, x, y, rid, train_fn, predict_fn,
                                          plan["train_kwargs"])
        assert set(scores["recording_id"]) == set(fold["test_ids"])
        assert len(scores) == 3 * len(fold["test_ids"])
        assert calls["n_train"] == 3 * len(fold["train_ids"])
        assert calls["n_val"] == 3 * len(fold["val_ids"])
        assert calls["kw"]["patience"] == 15 and "recording_ids_train" not in calls["kw"]
        assert info["epochs_run"] == 3 and info["best_val_loss"] == 0.6
        assert info["test_recording_auc"] > 0.8

    def test_class_recording_weighting_passes_ids(self, world):
        """Checks that class recording weighting passes ids."""
        hooks, plan, x, y, rid, train_fn, predict_fn, calls = world
        kw = dict(plan["train_kwargs"], weighting="class_recording")
        hooks.run_cnn_fold(plan["folds"][1], x, y, rid, train_fn, predict_fn, kw,
                           checkpoint_path="c.keras")
        assert len(calls["kw"]["recording_ids_train"]) == calls["n_train"]
        assert calls["kw"]["checkpoint_path"] == "c.keras"

    def test_unknown_recording_raises(self, world):
        """Checks that unknown recording raises."""
        hooks, plan, x, y, rid, train_fn, predict_fn, calls = world
        fold = dict(plan["folds"][0], test_ids=plan["folds"][0]["test_ids"] + ["zzz9"])
        with pytest.raises(ValueError, match="no cycles"):
            hooks.run_cnn_fold(fold, x, y, rid, train_fn, predict_fn, plan["train_kwargs"])
        overlap = dict(plan["folds"][0], val_ids=plan["folds"][0]["test_ids"][:2])
        with pytest.raises(ValueError, match="overlap"):
            hooks.run_cnn_fold(overlap, x, y, rid, train_fn, predict_fn, plan["train_kwargs"])

    def test_colab_output_is_read_back_by_the_pipeline(self, world, settings, tmp_path):
        """Checks that colab output is read back by the pipeline."""
        hooks, plan, x, y, rid, train_fn, predict_fn, calls = world
        parts = [hooks.run_cnn_fold(f, x, y, rid, train_fn, predict_fn, plan["train_kwargs"])[0]
                 for f in plan["folds"]]
        hooks.save_cycle_scores(parts, tmp_path / "s.csv")
        lodo = tp.load_cnn_scores(tmp_path / "s.csv", plan, settings)
        final = tp.load_cnn_scores(tmp_path / "s.csv", plan, settings, ["final"])
        assert set(lodo["held_out"]) == set("acdef") and set(final["held_out"]) == {"b"}
        with pytest.raises(ValueError, match="probabilities"):
            hooks.save_cycle_scores([parts[0].assign(score=2.0)], tmp_path / "bad.csv")
        with pytest.raises(ValueError, match="no fold"):
            hooks.save_cycle_scores([], tmp_path / "none.csv")


# ------------------------------------------- weighting, within-database, diagnose
class TestWeightingAndDiagnose:
    """Tests for weighting and diagnose."""
    def _spy(self, monkeypatch):
        """Helper: spy."""
        seen = {}
        real = tp.AdaBoostAbstain.fit

        def fit(self, X, y, sample_weight=None):
            """Helper: fit."""
            seen.setdefault("calls", []).append((len(X), None if sample_weight is None
                                                 else np.asarray(sample_weight)))
            return real(self, X, y, sample_weight=sample_weight)
        monkeypatch.setattr(tp.AdaBoostAbstain, "fit", fit)
        return seen

    def test_default_has_no_weights(self, data, settings, monkeypatch):
        """Checks that default has no weights."""
        seen = self._spy(monkeypatch)
        tp._fit_adaboost(data, {**settings, "adaboost_weighting": "none"},
                         np.flatnonzero(data.groups != "b"))
        assert seen["calls"][0][1] is None

    def test_equal_database_weights_sum_equally(self, data, settings, monkeypatch):
        """Checks that equal database weights sum equally."""
        seen = self._spy(monkeypatch)
        s = {**settings, "adaboost_weighting": "equal_database"}
        idx = np.flatnonzero(data.groups != "b")
        tp._fit_adaboost(data, s, idx)
        w = seen["calls"][0][1]
        sums = pd.Series(w).groupby(data.groups[idx]).sum()
        assert np.allclose(sums, sums.iloc[0])

    def test_excluded_group_never_trained_on(self, data, settings, monkeypatch):
        """Checks that excluded group never trained on."""
        seen = self._spy(monkeypatch)
        s = {**settings, "train_exclude_groups": ("e",)}
        idx = np.flatnonzero(data.groups != "b")
        tp._fit_adaboost(data, s, idx)
        assert seen["calls"][0][0] == len(idx) - int((data.groups == "e").sum())

    def test_bad_weighting_option(self, data, settings):
        """Checks that bad weighting option."""
        with pytest.raises(ValueError, match="equal_database"):
            tp._fit_adaboost(data, {**settings, "adaboost_weighting": "x"}, np.arange(50))

    def test_within_database_scores_every_dev_recording_once(self, data, settings):
        """Checks that within database scores every dev recording once."""
        oof = tp.run_within_database_cv(data, settings)
        dev = data.ids[data.groups != "b"]
        assert sorted(oof["recording_id"]) == sorted(dev)
        assert oof["score"].notna().all() and not (oof["held_out"] == "b").any()
        assert set(oof["fold"]) == set(range(5))
        pooled = tp._per_database_metrics(oof, 0.5)
        assert pooled["roc_auc"].mean() > 0.7              # features are informative
        again = tp.run_within_database_cv(data, settings)
        np.testing.assert_array_equal(oof["score"], again["score"])

    def test_within_database_fold_model_never_sees_its_test_rows(self, data, settings,
                                                                 monkeypatch):
        """Checks that within database fold model never sees its test rows."""
        sizes = []
        real = tp._fit_adaboost
        monkeypatch.setattr(tp, "_fit_adaboost",
                            lambda d, s, idx: (sizes.append(len(idx)), real(d, s, idx))[1])
        tp.run_within_database_cv(data, settings)
        n_dev = int((data.groups != "b").sum())
        assert len(sizes) == 5 and all(abs(n - 0.8 * n_dev) < 0.03 * n_dev for n in sizes)

    def test_diagnose_stage_writes_tables(self, data, settings, tmp_path):
        """Checks that diagnose stage writes tables."""
        out = tp.run_diagnose_stage(data, settings, tmp_path / "run")
        assert len(out["macc"]) == 5 and list(out["macc"].columns)[:5] == list("acdef")
        assert "mean" in out["auc"].columns
        for name in ("diagnose_macc.csv", "diagnose_auc.csv", "diagnose_report.txt"):
            assert (tmp_path / "run" / name).exists()
        # random split inside databases is easier than leave-one-database-out here too
        assert out["auc"].iloc[3]["mean"] > 0.5

    def test_diagnose_ignores_holdout_labels(self, tmp_path, settings):
        """Checks that diagnose ignores holdout labels."""
        res = []
        for i, flip in enumerate((False, True)):
            t = make_table()
            if flip:
                m = t["sub_db"] == "b"
                t.loc[m, "label"] = 1 - t.loc[m, "label"]
            p = tmp_path / f"f{i}.csv"
            t.to_csv(p, index=False)
            d = tp.load_feature_table(p, settings["development_groups"], "b")
            res.append(tp.run_diagnose_stage(d, settings, tmp_path / f"r{i}")["macc"])
        pd.testing.assert_frame_equal(res[0], res[1])

    def test_cli_diagnose(self, tmp_path, monkeypatch):
        """Checks that cli diagnose."""
        from data.features import FEATURE_NAMES
        out = tmp_path / "outputs"
        out.mkdir(parents=True)
        monkeypatch.setattr(cfg, "OUTPUT_DIR", out)
        make_table(names=list(FEATURE_NAMES)).to_csv(out / cfg.TRAINING["features_file"],
                                                     index=False)
        small = copy.deepcopy(cfg.TRAINING)
        small["adaboost"]["n_estimators"] = 8
        monkeypatch.setattr(cfg, "TRAINING", small)
        assert run_train.main(["--stage", "diagnose", "--run-name", "T"]) == 2   # no run folder
        assert run_train.main(["--stage", "adaboost", "--run-name", "T", "--quiet"]) == 0
        assert run_train.main(["--stage", "diagnose", "--run-name", "T"]) == 0
        assert (out / "runs" / "T" / "diagnose_report.txt").exists()
