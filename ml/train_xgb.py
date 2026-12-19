"""Throttle early-warning model: XGBoost vs baselines, SHAP, cost-benefit thresholding, MLflow.

    python ml/train_xgb.py                      # features from PostgreSQL (read-only role)
    python ml/train_xgb.py --source data/raw/ml_features_cdu.csv   # DVC snapshot
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from mlflow.models import infer_signature
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg  # noqa: E402
import stats_guardrails as sg  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
MODEL_NAME = "sirkulyr-throttle-xgb"


def cost_curve(y: np.ndarray, score: np.ndarray, cost_fn: float, cost_fp: float,
               n_grid: int = 400) -> pd.DataFrame:
    """Expected cost for every threshold: FN * cost_fn + FP * cost_fp (per row = per minute)."""
    grid = np.unique(np.quantile(score, np.linspace(0, 1, n_grid)))
    rows = []
    pos, neg = y.sum(), (~y).sum()
    for t in grid:
        pred = score >= t
        tp = int((pred & y).sum()); fp = int((pred & ~y).sum()); fn = int(pos - tp)
        rows.append({"threshold": float(t), "tp": tp, "fp": fp, "fn": fn,
                     "precision": tp / max(tp + fp, 1), "recall": tp / max(pos, 1),
                     "cost": fn * cost_fn + fp * cost_fp})
    out = pd.DataFrame(rows)
    # "never alert" = threshold above the max score
    out.loc[len(out)] = {"threshold": float("inf"), "tp": 0, "fp": 0, "fn": int(pos), "precision": 0.0,
                         "recall": 0.0, "cost": pos * cost_fn}
    return out


def metrics_at(y, pred) -> dict:
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum()); fn = int(y.sum() - tp)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp / max(tp + fp, 1), "recall": tp / max(y.sum(), 1)}


def summarise(name, y, score) -> dict:
    return {"model": name, "pr_auc": average_precision_score(y, score),
            "roc_auc": roc_auc_score(y, score)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="db")
    ap.add_argument("--experiment", default="sirkulyr-throttle")
    ap.add_argument("--cost-fn", type=float, default=10.0, help="USD-equivalent cost of a missed positive minute")
    ap.add_argument("--cost-fp", type=float, default=1.0, help="USD-equivalent cost of a false-alert minute")
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    cfg.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    df = cfg.load_features(args.source)
    train, val, test = cfg.time_split(df)
    y_tr, y_va, y_te = (d[cfg.TARGET].to_numpy() for d in (train, val, test))
    print(f"rows train/val/test = {len(train):,}/{len(val):,}/{len(test):,}; "
          f"positives = {y_tr.sum()}/{y_va.sum()}/{y_te.sum()}")
    if min(y_tr.sum(), y_va.sum(), y_te.sum()) == 0:
        sys.exit("A split has no positive samples; regenerate data with events in every period.")

    X_tr, X_va, X_te = (d[cfg.FEATURES] for d in (train, val, test))
    spw = float((~y_tr).sum() / max(y_tr.sum(), 1))
    clf = xgb.XGBClassifier(
        n_estimators=600, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=5, reg_lambda=2.0, scale_pos_weight=min(spw, 50.0), tree_method="hist",
        eval_metric="aucpr", early_stopping_rounds=40, random_state=cfg.SEED, n_jobs=-1)
    clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    logit = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5))
    logit.fit(X_tr, y_tr)

    scores_te = {
        "persistence (is_throttling_now)": test["is_throttling_now"].to_numpy().astype(float),
        "rule: gpu_temp_max_c": test["gpu_temp_max_c"].fillna(0).to_numpy(),
        "logistic_regression": logit.predict_proba(X_te)[:, 1],
        "xgboost": clf.predict_proba(X_te)[:, 1],
    }
    onset = ~test["is_throttling_now"].to_numpy()  # early-warning regime: not throttling yet

    table = []
    for name, s in scores_te.items():
        r_all = summarise(name, y_te, s)
        r_on = summarise(name, y_te[onset], s[onset])
        table.append({"model": name, "pr_auc_all": r_all["pr_auc"], "roc_auc_all": r_all["roc_auc"],
                      "pr_auc_onset": r_on["pr_auc"], "roc_auc_onset": r_on["roc_auc"]})
    comp = pd.DataFrame(table).set_index("model")
    print("\n", comp.round(4).to_string(), sep="")
    print(f"onset subset: {int(onset.sum()):,} rows, {int(y_te[onset].sum())} positives")

    # Threshold is selected strictly on validation cost, then evaluated once on test
    s_va = clf.predict_proba(X_va)[:, 1]
    cc_va = cost_curve(y_va, s_va, args.cost_fn, args.cost_fp)
    best = cc_va.loc[cc_va.cost.idxmin()]
    thr = float(best.threshold)
    s_te = scores_te["xgboost"]
    pred_te = s_te >= thr
    m_te = metrics_at(y_te, pred_te)
    cost_model = m_te["fn"] * args.cost_fn + m_te["fp"] * args.cost_fp
    cost_never = int(y_te.sum()) * args.cost_fn
    p_persist = scores_te["persistence (is_throttling_now)"] >= 0.5
    m_pers = metrics_at(y_te, p_persist)
    cost_pers = m_pers["fn"] * args.cost_fn + m_pers["fp"] * args.cost_fp
    rec_ci = sg.wilson_ci(m_te["tp"], int(y_te.sum()))
    print(f"\nthreshold(val, min cost) = {thr:.4f} | test: precision {m_te['precision']:.3f} "
          f"recall {m_te['recall']:.3f} (95% CI {rec_ci[0]:.3f}-{rec_ci[1]:.3f})")
    print(f"test cost: model {cost_model:,.0f} | persistence {cost_pers:,.0f} | no-model {cost_never:,.0f}")

    day = (test["rack_id"] + "_" + test["ts"].dt.strftime("%Y-%m-%d")).to_numpy()
    base_pred = p_persist
    mcn = sg.mcnemar_exact(y_te, pred_te, base_pred)
    boot = sg.cluster_bootstrap_pr_auc_diff(
        y_te[onset], s_te[onset], scores_te["persistence (is_throttling_now)"][onset], day[onset], n_boot=300)
    boot_lr = sg.cluster_bootstrap_pr_auc_diff(
        y_te[onset], s_te[onset], scores_te["logistic_regression"][onset], day[onset], n_boot=300)
    print("McNemar XGB vs persistence:", mcn)
    print("PR-AUC(onset) XGB - persistence:", boot)
    print("PR-AUC(onset) XGB - logistic   :", boot_lr)

    sample = X_te.sample(min(3000, len(X_te)), random_state=cfg.SEED)
    sv = shap.TreeExplainer(clf).shap_values(sample)
    shap.summary_plot(sv, sample, show=False, max_display=15)
    plt.tight_layout(); shap_png = cfg.ARTIFACT_DIR / "shap_summary.png"
    plt.savefig(shap_png, dpi=130); plt.close()
    shap_imp = pd.Series(np.abs(sv).mean(0), index=cfg.FEATURES).sort_values(ascending=False)
    shap_imp.to_csv(cfg.ARTIFACT_DIR / "shap_importance.csv", header=["mean_abs_shap"])
    print("\ntop SHAP features:\n", shap_imp.head(8).round(4).to_string(), sep="")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for name, s in scores_te.items():
        p, r, _ = precision_recall_curve(y_te[onset], s[onset])
        ax[0].plot(r, p, label=name)
    ax[0].set_xlabel("recall"); ax[0].set_ylabel("precision"); ax[0].set_title("PR curve (onset regime, test)")
    ax[0].legend(fontsize=7)
    fin = cc_va[np.isfinite(cc_va.threshold)]
    ax[1].plot(fin.threshold, fin.cost); ax[1].axvline(thr, color="r", ls="--", label=f"optimum {thr:.3f}")
    ax[1].set_xlabel("threshold"); ax[1].set_ylabel("validation cost"); ax[1].set_title("Cost-benefit threshold")
    ax[1].legend(); plt.tight_layout()
    curves_png = cfg.ARTIFACT_DIR / "pr_and_cost_curves.png"; plt.savefig(curves_png, dpi=130); plt.close()

    clf.save_model(cfg.ARTIFACT_DIR / "xgb_throttle.json")
    meta = {"threshold": thr, "features": cfg.FEATURES, "cost_fn": args.cost_fn, "cost_fp": args.cost_fp,
            "test_precision": m_te["precision"], "test_recall": m_te["recall"]}
    (cfg.ARTIFACT_DIR / "xgb_throttle_meta.json").write_text(json.dumps(meta, indent=2))
    comp.to_csv(cfg.ARTIFACT_DIR / "model_comparison.csv")
    pd.DataFrame({"rack_id": test["rack_id"].to_numpy(), "ts": test["ts"].to_numpy(), "y": y_te,
                  "score_xgb": s_te, "persistence": scores_te["persistence (is_throttling_now)"]}
                 ).to_csv(cfg.ARTIFACT_DIR / "test_predictions.csv", index=False)

    if args.no_mlflow:
        return
    mlflow.set_tracking_uri(cfg.tracking_uri())
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name="xgboost-vs-baselines"):
        mlflow.log_params({**{f"xgb_{k}": v for k, v in clf.get_params().items()
                              if k in ("n_estimators", "learning_rate", "max_depth", "subsample",
                                       "colsample_bytree", "min_child_weight", "reg_lambda", "scale_pos_weight")},
                           "best_iteration": clf.best_iteration, "cost_fn": args.cost_fn, "cost_fp": args.cost_fp,
                           "n_features": len(cfg.FEATURES), "split": "chronological 60/20/20 + 60min purge"})
        for name, row in comp.iterrows():
            key = name.split(" ")[0].replace(":", "")
            for m, v in row.items():
                mlflow.log_metric(f"{key}_{m}", float(v))
        mlflow.log_metrics({"threshold": thr, "test_precision": m_te["precision"], "test_recall": m_te["recall"],
                            "test_recall_ci_low": rec_ci[0], "test_recall_ci_high": rec_ci[1],
                            "test_cost_model": cost_model, "test_cost_persistence": cost_pers,
                            "test_cost_no_model": cost_never, "mcnemar_p_vs_persistence": mcn["p_value"],
                            "prauc_diff_vs_persistence": boot["diff"], "prauc_diff_vs_persistence_p": boot["p_one_sided"],
                            "prauc_diff_vs_logistic": boot_lr["diff"], "prauc_diff_vs_logistic_p": boot_lr["p_one_sided"]})
        for f in (shap_png, curves_png, cfg.ARTIFACT_DIR / "shap_importance.csv", cfg.ARTIFACT_DIR / "model_comparison.csv",
                  cfg.ARTIFACT_DIR / "xgb_throttle_meta.json"):
            mlflow.log_artifact(str(f))
        sig = infer_signature(X_te.head(100), clf.predict_proba(X_te.head(100))[:, 1])
        info = mlflow.xgboost.log_model(
            clf, name="model", signature=sig, input_example=X_te.head(5),
            registered_model_name=None if args.no_register else MODEL_NAME)
        print("MLflow run:", mlflow.active_run().info.run_id, "| model uri:", info.model_uri)
        if not args.no_register:
            client = mlflow.MlflowClient()
            ver = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
            client.set_registered_model_alias(MODEL_NAME, "candidate", str(ver))
            client.set_model_version_tag(MODEL_NAME, str(ver), "threshold", f"{thr:.6f}")
            print(f"registered {MODEL_NAME} v{ver} alias=candidate")


if __name__ == "__main__":
    main()
