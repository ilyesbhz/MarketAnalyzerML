"""Full evaluation of the salary bracket classifier (company-grouped cross-validation).

    python -m src.models.evaluate_salary

The same 5-fold GroupKFold as train_salary (a company is never in both the training and the
validation fold). For each model: accuracy, macro and weighted F1, precision / recall / F1 per
bracket, ROC-AUC (one bracket against the rest, from the predicted probabilities), log loss,
calibration error, and two ordinal errors on the bracket index (0 to 3): MAE and RMSE. Each metric is
given pooled over all out-of-fold predictions and as the mean and standard deviation over the 5 folds;
the final model is also compared fold by fold with the previous logistic regression (on how many of
the 5 folds it is better). Figures: the normalised confusion matrix and the ROC curves of the final
model.

Writes data/models/salary_evaluation.json and two figures in data/models/figures/.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,  # noqa: E402
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold  # noqa: E402

import config  # noqa: E402
from src.models.train_salary import (BRACKETS, CHOSEN, bracket_of, candidates, confidence_error,  # noqa: E402
                                     load_jobs)

OUT_JSON = config.MODEL_DIR / "salary_evaluation.json"
FIG_DIR = config.MODEL_DIR / "figures"
K = len(BRACKETS)
PREVIOUS = "logreg (previous model)"
HIGHER_IS_BETTER = {"accuracy": True, "macro_f1": True, "weighted_f1": True, "roc_auc_macro": True,
                    "log_loss": False, "mae_brackets": False, "rmse_brackets": False,
                    "within_one_bracket": True, "calibration_error": False}


def cv_probabilities(make, X, y, groups):
    for train_idx, val_idx in GroupKFold(n_splits=5).split(X, y, groups):
        model = make().fit(X.iloc[train_idx], y[train_idx])
        p = model.predict_proba(X.iloc[val_idx])
        if p.shape[1] < K:                                  # a class absent from a training fold
            full = np.zeros((len(val_idx), K))
            full[:, model.classes_] = p
            p = full
        yield val_idx, p, np.asarray(model.predict(X.iloc[val_idx]))


def metrics(y, proba, pred):
    """Every summary metric of one set of predictions (one fold, or all out-of-fold predictions)."""
    safe = np.clip(proba, 1e-12, 1)
    safe = safe / safe.sum(axis=1, keepdims=True)
    auc = []
    for k in range(K):
        try:
            auc.append(float(roc_auc_score(y == k, proba[:, k])))
        except ValueError:                                  # a bracket absent from this fold
            auc.append(float("nan"))
    err = pred - y
    conf = proba[np.arange(len(y)), pred]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "roc_auc_macro": float(np.nanmean(auc)),
        "log_loss": float(log_loss(y, safe, labels=range(K))),
        "calibration_error": confidence_error(pred == y, conf),
        "mae_brackets": float(np.abs(err).mean()),
        "rmse_brackets": float(np.sqrt((err ** 2).mean())),
        "within_one_bracket": float((np.abs(err) <= 1).mean()),
    }, auc


def evaluate(name, make, X, y, groups):
    proba, pred = np.zeros((len(y), K)), np.zeros(len(y), dtype=int)
    per_fold = []
    for val_idx, p, pv in cv_probabilities(make, X, y, groups):
        proba[val_idx], pred[val_idx] = p, pv
        per_fold.append(metrics(y[val_idx], p, pv)[0])
    pooled, auc = metrics(y, proba, pred)
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=range(K), zero_division=0)
    return {
        **pooled,
        "per_bracket": {BRACKETS[k]: {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]),
                                      "support": int(n[k]), "roc_auc": auc[k]} for k in range(K)},
        "folds": {m: {"mean": float(np.mean([fm[m] for fm in per_fold])),
                      "std": float(np.std([fm[m] for fm in per_fold])),
                      "values": [fm[m] for fm in per_fold]} for m in HIGHER_IS_BETTER},
    }, proba, pred


def compare(final, previous):
    """Final model against the previous one: mean gap, the final model's fold standard deviation, and
    on how many folds the final model is better (the folds are the same for both models)."""
    out = {}
    for m, higher in HIGHER_IS_BETTER.items():
        a, b = np.array(final["folds"][m]["values"]), np.array(previous["folds"][m]["values"])
        out[m] = {"gap": float(a.mean() - b.mean()), "final_std": final["folds"][m]["std"],
                  "folds_better": int(((a > b) if higher else (a < b)).sum()), "folds": len(a)}
    return out


def plot(y, proba, pred):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y, pred, labels=range(K))
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=9,
                    color="white" if cmn[i, j] > 0.55 else "black")
    ax.set_xticks(range(K), BRACKETS)
    ax.set_yticks(range(K), BRACKETS)
    ax.set_xlabel("Predicted bracket (TND / month)")
    ax.set_ylabel("True bracket")
    ax.set_title("Confusion matrix (share of each true bracket)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "salary_confusion_matrix.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for k in range(K):
        fpr, tpr, _ = roc_curve(y == k, proba[:, k])
        ax.plot(fpr, tpr, label=f"{BRACKETS[k]} (AUC {roc_auc_score(y == k, proba[:, k]):.2f})")
    ax.plot([0, 1], [0, 1], ":", color="grey", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Final salary model: ROC curves (one bracket vs the rest)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "salary_roc_curves.png", dpi=160)
    plt.close(fig)


def main():
    jobs = load_jobs()
    labeled = jobs[jobs["salary_kind"] == "bracket"].reset_index(drop=True)
    y = labeled["salary_min"].map(bracket_of).to_numpy()
    groups = labeled["company_key"].to_numpy()
    print(f"{len(labeled)} postings with a stated bracket, {len(set(groups))} companies")
    results, chosen = {}, None
    for name, make in candidates().items():
        results[name], proba, pred = evaluate(name, make, labeled, y, groups)
        if name == CHOSEN:
            chosen = (proba, pred)
        r = results[name]
        print(f"\n{name} (pooled): accuracy {r['accuracy']:.3f} | macro F1 {r['macro_f1']:.3f} | weighted F1 "
              f"{r['weighted_f1']:.3f} | ROC-AUC {r['roc_auc_macro']:.3f} | log loss {r['log_loss']:.3f} | "
              f"MAE {r['mae_brackets']:.3f} | RMSE {r['rmse_brackets']:.3f} brackets | calib. {r['calibration_error']:.3f}")
        print("   fold mean +/- std: " + " | ".join(f"{m} {v['mean']:.3f} +/- {v['std']:.3f}"
                                                   for m, v in r["folds"].items()))
        for b, v in r["per_bracket"].items():
            print(f"   {b:<10} precision {v['precision']:.2f} recall {v['recall']:.2f} F1 {v['f1']:.2f} "
                  f"AUC {v['roc_auc']:.2f} (n={v['support']})")
    comparison = compare(results[CHOSEN], results[PREVIOUS])
    print(f"\n{CHOSEN} against {PREVIOUS} (same 5 folds):")
    for m, c in comparison.items():
        verdict = "larger than" if abs(c["gap"]) > c["final_std"] else "within"
        print(f"   {m:<20} gap {c['gap']:+.3f} ({verdict} one fold std {c['final_std']:.3f}); "
              f"better on {c['folds_better']}/{c['folds']} folds")
    plot(y, *chosen)
    OUT_JSON.write_text(json.dumps({"postings": len(labeled), "cv": "5-fold GroupKFold by company",
                                    "results": results, "final_vs_previous": comparison}, indent=1),
                        encoding="utf-8")
    print(f"\nSaved: {OUT_JSON} and 2 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
