"""Learning curves and a validation curve: would more data help, and is the model over- or underfitting?

    python -m src.models.learning_curves

Scores are accuracy (share of correct answers) and log loss (cross-entropy: the average of
-log(probability given to the correct class), the quantity logistic regression minimises; lower is
better, and it also penalises confident mistakes). Each is measured on the training postings and on
held-out postings: a large gap between the two means overfitting, two high and close values mean
underfitting.

1. Salary bracket model, learning curve. Inside the same 5-fold cross-validation grouped by company
   as train_salary, the training folds are cut to 10%, 25%, 50%, 75% and 100% of their companies
   (whole companies are kept or dropped); the validation folds stay complete. The final model
   (salary_mix) and the previous logistic regression are trained at each size.
2. Salary bracket model, validation curve. The same folds with all training postings, for a range
   of regularisation strengths C (small C = strong regularisation, simpler model).
3. Seniority. A TF-IDF model on hand labels (development postings) and the weak model on the
   rules' labels (see weak_seniority) are trained on growing samples and scored on the fresh test
   set (150 random postings, reviewed labels). For the weak model, 20% of the rule-labeled postings
   are kept aside, so its loss is measured three ways: on its training postings, on held-out
   postings labeled the same way (overfitting), and on the hand labels of the test set (which also
   includes the gap between the rules' labels and the truth).

Writes data/models/learning_curves.json and five figures in data/models/figures/.

    python -m src.models.learning_curves --salary-only   # recompute 1-2, keep the saved seniority results
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, log_loss  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

import config  # noqa: E402
import src.models.train_classifiers as T  # noqa: E402
import src.models.weak_seniority as W  # noqa: E402
from src.models.train_salary import SalaryMix, bracket_of, load_jobs, logreg  # noqa: E402

FRACTIONS = [0.1, 0.25, 0.5, 0.75, 1.0]
C_VALUES = [0.01, 0.03, 0.1, 0.3, 0.5, 1, 3, 10, 30, 100]
CHOSEN_C = 0.5
HAND_SIZES = [25, 50, 100, 150, 200]
WEAK_SIZES = [250, 500, 1000, 2000, 4000]
SEEDS = [0, 1, 2]
BRACKETS = [0, 1, 2, 3]
OUT_JSON = config.MODEL_DIR / "learning_curves.json"
FIG_DIR = config.MODEL_DIR / "figures"
NAMES = {"salary_mix": "final mixed model", "logreg (previous model)": "previous logistic regression"}


def salary_data():
    jobs = load_jobs()
    labeled = jobs[jobs["salary_kind"] == "bracket"].reset_index(drop=True)
    return labeled, labeled["salary_min"].map(bracket_of).to_numpy(), labeled["company_key"].to_numpy()


def fit_scores(model, X_train, y_train, X_val, y_val):
    """Accuracy, within-one and log loss on the training and validation postings."""
    out = {}
    for part, X, y in (("train", X_train, y_train), ("val", X_val, y_val)):
        proba = model.predict_proba(X)
        pred = model.predict(X)
        out[f"{part}_accuracy"] = accuracy_score(y, pred)
        out[f"{part}_within_one"] = float((np.abs(y - pred) <= 1).mean())
        out[f"{part}_log_loss"] = log_loss(y, proba, labels=BRACKETS)
    out["val_macro_f1"] = f1_score(y_val, model.predict(X_val), average="macro", zero_division=0)
    return out


def salary_curve(labeled, y, groups):
    rows = []
    for fold, (train_idx, val_idx) in enumerate(GroupKFold(n_splits=5).split(labeled, y, groups)):
        order = np.random.default_rng(fold).permutation(np.unique(groups[train_idx]))
        for frac in FRACTIONS:
            keep = set(order[:max(2, int(round(frac * len(order))))])
            sub = train_idx[np.isin(groups[train_idx], list(keep))]
            for name, make in (("salary_mix", SalaryMix), ("logreg (previous model)", logreg)):
                model = make().fit(labeled.iloc[sub], y[sub])
                rows.append({"fold": fold, "fraction": frac, "train_postings": len(sub), "model": name,
                             **fit_scores(model, labeled.iloc[sub], y[sub], labeled.iloc[val_idx], y[val_idx])})
        print(f"  salary learning curve: fold {fold + 1}/5 done")
    return rows


def salary_validation_curve(labeled, y, groups):
    rows = []
    for fold, (train_idx, val_idx) in enumerate(GroupKFold(n_splits=5).split(labeled, y, groups)):
        for c in C_VALUES:
            model = SalaryMix(C=c).fit(labeled.iloc[train_idx], y[train_idx])
            rows.append({"fold": fold, "C": c, **fit_scores(model, labeled.iloc[train_idx], y[train_idx],
                                                             labeled.iloc[val_idx], y[val_idx])})
        print(f"  salary validation curve: fold {fold + 1}/5 done")
    return rows


def seniority_curve():
    train, dev, test = W.load_sets()
    y = test["seniority"].to_numpy()
    rows = []
    for size in HAND_SIZES + [len(dev)]:
        for seed in SEEDS if size < len(dev) else [0]:
            sample = dev.sample(n=min(size, len(dev)), random_state=seed)
            pred = T._classifier("seniority").fit(sample["text"], sample["seniority"]).predict(test["text"])
            rows.append({"labels": "hand labels", "train_postings": len(sample), "seed": seed, **W.scores(y, pred)})
    print("  seniority, hand labels done")

    held = train.sample(frac=0.2, random_state=0)
    pool = train.drop(held.index)
    for size in WEAK_SIZES + [len(pool)]:
        for seed in SEEDS if size < len(pool) else [0]:
            sample = pool.sample(n=min(size, len(pool)), random_state=seed)
            model = W.make_model().fit(sample["text"], sample["label"])
            levels = list(model.classes_)
            rows.append({
                "labels": "rules' labels (weak supervision)", "train_postings": len(sample), "seed": seed,
                **W.scores(y, model.predict(test["text"])),
                "train_log_loss": log_loss(sample["label"], model.predict_proba(sample["text"]), labels=levels),
                "heldout_log_loss": log_loss(held["label"], model.predict_proba(held["text"]), labels=levels),
                "test_log_loss": log_loss(y, model.predict_proba(test["text"]), labels=levels),
            })
        print(f"  seniority, rules' labels: {size} postings done")
    return rows, W.scores(y, test["rules_seniority"]), len(held)


def mean_by(rows, key, value, **where):
    groups = {}
    for r in rows:
        if all(r.get(k) == v for k, v in where.items()) and value in r:
            groups.setdefault(r[key], []).append(r[value])
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in sorted(groups.items())}


def line(ax, rows, key, value, style, label, x_from=None, color=None, **where):
    m = mean_by(rows, key, value, **where)
    xs = list(mean_by(rows, key, x_from, **where).values()) if x_from else list(m)
    xs = [x[0] if isinstance(x, tuple) else x for x in xs]
    ax.errorbar(xs, [v[0] for v in m.values()], yerr=[v[1] for v in m.values()], fmt=style, capsize=3,
                label=label, color=color)
    return xs, m


def plot_salary_accuracy(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in ((axes[0], "accuracy", "Exact bracket"), (axes[1], "within_one", "Within one bracket")):
        for name, style in (("salary_mix", "-o"), ("logreg (previous model)", "--s")):
            line(ax, rows, "fraction", f"val_{metric}", style, f"{NAMES[name]} (validation)", "train_postings", model=name)
        if metric == "accuracy":
            line(ax, rows, "fraction", "train_accuracy", ":^", "final mixed model (training postings)",
                 "train_postings", model="salary_mix")
        ax.set_title(title)
        ax.set_xlabel("Training postings (company-grouped folds)")
        ax.set_ylabel("Accuracy")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curve_salary.png", dpi=160)
    plt.close(fig)


def plot_salary_loss(rows):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, color in (("salary_mix", "#e70013"), ("logreg (previous model)", "#4C78A8")):
        line(ax, rows, "fraction", "val_log_loss", "-o", f"{NAMES[name]}, validation", "train_postings",
             color=color, model=name)
        line(ax, rows, "fraction", "train_log_loss", "--^", f"{NAMES[name]}, training", "train_postings",
             color=color, model=name)
    ax.set_title("Salary model: training and validation loss")
    ax.set_xlabel("Training postings (company-grouped folds)")
    ax.set_ylabel("Log loss (lower is better)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curve_salary_loss.png", dpi=160)
    plt.close(fig)


def plot_validation_curve(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for part, style, color in (("train", "--^", "#9aa3b2"), ("val", "-o", "#e70013")):
        label = "training postings" if part == "train" else "validation postings"
        line(axes[0], rows, "C", f"{part}_log_loss", style, label, color=color)
        line(axes[1], rows, "C", f"{part}_accuracy", style, label, color=color)
    val = mean_by(rows, "C", "val_log_loss")
    best = min(val, key=lambda c: val[c][0])
    for ax, title, ylabel in ((axes[0], "Log loss", "Log loss (lower is better)"), (axes[1], "Exact-bracket accuracy", "Accuracy")):
        ax.axvline(CHOSEN_C, color="black", linewidth=1, linestyle=":", label=f"C used = {CHOSEN_C}")
        if best != CHOSEN_C:
            ax.axvline(best, color="grey", linewidth=1, linestyle="--", label=f"lowest validation loss, C = {best}")
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel("C (left: strong regularisation, right: weak)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Salary model: validation curve over the regularisation strength C")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "validation_curve_salary_C.png", dpi=160)
    plt.close(fig)
    return best


def plot_seniority(rows, rules):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in ((axes[0], "accuracy", "Accuracy"), (axes[1], "macro_f1", "Macro F1")):
        for labels, style in (("hand labels", "--s"), ("rules' labels (weak supervision)", "-o")):
            line(ax, rows, "train_postings", metric, style, f"TF-IDF model, {labels}", labels=labels)
        ax.axhline(rules[metric], color="black", linewidth=1, label="rules")
        ax.set_xscale("log")
        ax.set_title(f"Seniority on the fresh test set: {title}")
        ax.set_xlabel("Training postings (log scale)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curve_seniority.png", dpi=160)
    plt.close(fig)


def plot_seniority_loss(rows):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    weak = "rules' labels (weak supervision)"
    for value, style, label in (("train_log_loss", "--o", "training postings (rules' labels)"),
                                ("heldout_log_loss", "-o", "held-out postings (rules' labels)"),
                                ("test_log_loss", "-s", "fresh test set (hand labels)")):
        line(ax, rows, "train_postings", value, style, label, labels=weak)
    ax.set_xscale("log")
    ax.set_title("Seniority model trained on the rules' labels: loss")
    ax.set_xlabel("Training postings (log scale)")
    ax.set_ylabel("Log loss (lower is better)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curve_seniority_loss.png", dpi=160)
    plt.close(fig)


def show(title, table):
    print(title)
    for name, values in table.items():
        print(f"  {name:<34} " + " | ".join(f"{k}: {v[0]:.3f}" for k, v in values.items()))


def plot_all(salary, validation, seniority, rules):
    plot_salary_accuracy(salary)
    plot_salary_loss(salary)
    best_c = plot_validation_curve(validation)
    plot_seniority(seniority, rules)
    plot_seniority_loss(seniority)
    return best_c


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if "--plot-only" in sys.argv:            # redraw the figures from the saved results
        saved = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        plot_all(saved["salary"], saved["salary_validation_curve"], saved["seniority"], saved["seniority_rules"])
        print(f"Redrew 5 figures in {FIG_DIR}")
        return
    labeled, y, groups = salary_data()
    print(f"Salary bracket model ({len(labeled)} postings with a stated bracket)")
    salary = salary_curve(labeled, y, groups)
    validation = salary_validation_curve(labeled, y, groups)
    if "--salary-only" in sys.argv:          # seniority results do not depend on the salary model
        saved = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        seniority, rules, held_out = saved["seniority"], saved["seniority_rules"], "saved"
    else:
        print("Seniority")
        seniority, rules, held_out = seniority_curve()

    best_c = plot_all(salary, validation, seniority, rules)

    for name in NAMES:
        show(f"\nSalary, {NAMES[name]} (keys = share of training companies):", {
            m: mean_by(salary, "fraction", m, model=name)
            for m in ("train_log_loss", "val_log_loss", "train_accuracy", "val_accuracy", "val_within_one")})
    show("\nSalary validation curve (keys = C):", {m: mean_by(validation, "C", m) for m in
                                                   ("train_log_loss", "val_log_loss", "train_accuracy", "val_accuracy")})
    print(f"  lowest validation loss at C = {best_c} (C used: {CHOSEN_C})")
    weak = "rules' labels (weak supervision)"
    show(f"\nSeniority, rules' labels (keys = training postings; {held_out} held-out rule-labeled postings):", {
        m: mean_by(seniority, "train_postings", m, labels=weak)
        for m in ("train_log_loss", "heldout_log_loss", "test_log_loss", "accuracy", "macro_f1")})
    show("\nSeniority, hand labels:", {m: mean_by(seniority, "train_postings", m, labels="hand labels")
                                       for m in ("accuracy", "macro_f1")})
    print(f"  rules: accuracy {rules['accuracy']:.3f} | macro F1 {rules['macro_f1']:.3f}")

    OUT_JSON.write_text(json.dumps({"salary_postings": len(labeled), "salary": salary,
                                    "salary_validation_curve": validation,
                                    "salary_best_C": best_c, "salary_C_used": CHOSEN_C,
                                    "seniority": seniority, "seniority_rules": rules}, indent=1), encoding="utf-8")
    print(f"\nSaved: {OUT_JSON} and 5 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
