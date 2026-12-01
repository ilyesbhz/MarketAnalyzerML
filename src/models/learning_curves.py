"""Learning curves: would more labeled data help?

    python -m src.models.learning_curves

1. Salary bracket model. Inside the same 5-fold cross-validation grouped by company as
   train_salary, the training folds are cut to 10%, 25%, 50%, 75% and 100% of their companies
   (whole companies are kept or dropped), and the validation folds stay complete. Both the final
   model (salary_mix) and the previous logistic regression are trained at each size; for the final
   model the score on its own training postings is also kept, to show the gap between training and
   validation (overfitting) at each size.
2. Seniority. Two text classifiers are trained on more and more postings and scored on the fresh test
   set (150 random postings, reviewed labels): a TF-IDF model on hand labels (development postings)
   and the weak model on the rules' labels (see weak_seniority). Each size is repeated with
   several random samples. The rules' own score is shown as a reference line.

Writes data/models/learning_curves.json and two figures in data/models/figures/.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

import config  # noqa: E402
import src.models.train_classifiers as T  # noqa: E402
import src.models.weak_seniority as W  # noqa: E402
from src.models.train_salary import SalaryMix, bracket_of, load_jobs, logreg  # noqa: E402

FRACTIONS = [0.1, 0.25, 0.5, 0.75, 1.0]
HAND_SIZES = [25, 50, 100, 150, 200]
WEAK_SIZES = [250, 500, 1000, 2000, 4000]
SEEDS = [0, 1, 2]
OUT_JSON = config.MODEL_DIR / "learning_curves.json"
FIG_DIR = config.MODEL_DIR / "figures"


def salary_curve():
    jobs = load_jobs()
    labeled = jobs[jobs["salary_kind"] == "bracket"].reset_index(drop=True)
    y = labeled["salary_min"].map(bracket_of).to_numpy()
    groups = labeled["company_key"].to_numpy()
    rows = []
    for fold, (train_idx, val_idx) in enumerate(GroupKFold(n_splits=5).split(labeled, y, groups)):
        companies = np.unique(groups[train_idx])
        rng = np.random.default_rng(fold)
        order = rng.permutation(companies)
        for frac in FRACTIONS:
            keep = set(order[:max(2, int(round(frac * len(companies))))])
            sub = train_idx[np.isin(groups[train_idx], list(keep))]
            for name, make in (("salary_mix", SalaryMix), ("logreg (previous model)", logreg)):
                model = make().fit(labeled.iloc[sub], y[sub])
                pred = model.predict(labeled.iloc[val_idx])
                row = {"fold": fold, "fraction": frac, "train_postings": len(sub), "model": name,
                       "val_accuracy": accuracy_score(y[val_idx], pred),
                       "val_within_one": float((np.abs(y[val_idx] - pred) <= 1).mean()),
                       "val_macro_f1": f1_score(y[val_idx], pred, average="macro", zero_division=0)}
                if name == "salary_mix":
                    row["train_accuracy"] = accuracy_score(y[sub], model.predict(labeled.iloc[sub]))
                rows.append(row)
            print(f"  salary fold {fold + 1}/5, {frac:.0%} of the companies ({len(sub)} postings) done")
    return rows


def seniority_curve():
    train, dev, test = W.load_sets()
    y = test["seniority"].to_numpy()
    rows = []
    for size in HAND_SIZES + [len(dev)]:
        for seed in SEEDS if size < len(dev) else [0]:
            sample = dev.sample(n=min(size, len(dev)), random_state=seed)
            if sample["seniority"].nunique() < 2:
                continue
            pred = T._classifier("seniority").fit(sample["text"], sample["seniority"]).predict(test["text"])
            rows.append({"labels": "hand labels", "train_postings": len(sample), "seed": seed,
                         **W.scores(y, pred)})
        print(f"  seniority, hand labels: {size} postings done")
    for size in WEAK_SIZES + [len(train)]:
        for seed in SEEDS if size < len(train) else [0]:
            sample = train.sample(n=min(size, len(train)), random_state=seed)
            pred = W.make_model().fit(sample["text"], sample["label"]).predict(test["text"])
            rows.append({"labels": "rules' labels (weak supervision)", "train_postings": len(sample),
                         "seed": seed, **W.scores(y, pred)})
        print(f"  seniority, rules' labels: {size} postings done")
    rules = W.scores(y, test["rules_seniority"])
    return rows, rules


def mean_by(rows, keys, value):
    out = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r[value])
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in sorted(out.items())}


def plot_salary(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in ((axes[0], "accuracy", "Exact bracket"), (axes[1], "within_one", "Within one bracket")):
        for name, style in (("salary_mix", "-o"), ("logreg (previous model)", "--s")):
            m = mean_by([r for r in rows if r["model"] == name], ["fraction"], f"val_{metric}")
            size = mean_by([r for r in rows if r["model"] == name], ["fraction"], "train_postings")
            xs = [size[k][0] for k in m]
            ax.errorbar(xs, [v[0] for v in m.values()], yerr=[v[1] for v in m.values()], fmt=style,
                        capsize=3, label=f"{'final mixed model' if name == 'salary_mix' else 'previous logistic regression'} (validation)")
        if metric == "accuracy":
            t = mean_by([r for r in rows if r["model"] == "salary_mix"], ["fraction"], "train_accuracy")
            ax.plot(xs, [v[0] for v in t.values()], ":^", color="grey", label="final mixed model (training postings)")
        ax.set_title(title)
        ax.set_xlabel("Training postings (company-grouped folds)")
        ax.set_ylabel("Accuracy")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curve_salary.png", dpi=160)
    plt.close(fig)


def plot_seniority(rows, rules):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in ((axes[0], "accuracy", "Accuracy"), (axes[1], "macro_f1", "Macro F1")):
        for labels, style in (("hand labels", "--s"), ("rules' labels (weak supervision)", "-o")):
            m = mean_by([r for r in rows if r["labels"] == labels], ["train_postings"], metric)
            ax.errorbar([k[0] for k in m], [v[0] for v in m.values()], yerr=[v[1] for v in m.values()],
                        fmt=style, capsize=3, label=f"TF-IDF model, {labels}")
        ax.axhline(rules[metric], color="black", linewidth=1, label="rules")
        ax.set_xscale("log")
        ax.set_title(f"Seniority on the fresh test set: {title}")
        ax.set_xlabel("Training postings (log scale)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curve_seniority.png", dpi=160)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("Salary bracket model")
    salary = salary_curve()
    print("Seniority")
    seniority, rules = seniority_curve()
    plot_salary(salary)
    plot_seniority(seniority, rules)

    print("\nSalary, validation accuracy / within one bracket (mean of 5 folds):")
    for name in ("salary_mix", "logreg (previous model)"):
        acc = mean_by([r for r in salary if r["model"] == name], ["fraction"], "val_accuracy")
        w1 = mean_by([r for r in salary if r["model"] == name], ["fraction"], "val_within_one")
        print(f"  {name:<24} " + " | ".join(f"{k[0]:.0%}: {acc[k][0]:.3f} / {w1[k][0]:.3f}" for k in acc))
    tr = mean_by([r for r in salary if r["model"] == "salary_mix"], ["fraction"], "train_accuracy")
    print("  salary_mix training acc  " + " | ".join(f"{k[0]:.0%}: {v[0]:.3f}" for k, v in tr.items()))
    print(f"\nSeniority on the fresh test set (rules: accuracy {rules['accuracy']:.3f}, macro F1 {rules['macro_f1']:.3f}):")
    for labels in ("hand labels", "rules' labels (weak supervision)"):
        acc = mean_by([r for r in seniority if r["labels"] == labels], ["train_postings"], "accuracy")
        f1 = mean_by([r for r in seniority if r["labels"] == labels], ["train_postings"], "macro_f1")
        print(f"  {labels:<34} " + " | ".join(f"{k[0]}: {acc[k][0]:.3f} / {f1[k][0]:.3f}" for k in acc))

    OUT_JSON.write_text(json.dumps({"salary": salary, "seniority": seniority, "seniority_rules": rules},
                                   indent=1), encoding="utf-8")
    print(f"\nSaved: {OUT_JSON}\n       {FIG_DIR / 'learning_curve_salary.png'}\n       "
          f"{FIG_DIR / 'learning_curve_seniority.png'}")


if __name__ == "__main__":
    main()
