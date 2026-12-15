"""What drives the salary bracket model?

    python -m src.models.explain_salary

1. Importance of each group of features, by permutation on held-out postings. Inside the same
   5-fold cross-validation grouped by company as train_salary, the model is trained on four folds;
   then, on the fifth, one group of columns (for example the title, or the region) is shuffled
   between postings, which breaks its link with the salary, and the loss of accuracy is measured.
   A large loss means the model relies on that group. Repeated 3 times per fold.
2. Words and features that raise or lower the predicted bracket. The final model contains three
   "pay above 1,000 / 1,500 / 2,000 TND" logistic regressions; the average of their coefficients
   gives one pay direction per feature (positive = higher bracket). The model is refit on all
   labeled postings. Coefficients describe the model's associations, not causes.
3. Odds ratios of those three binary logistic regressions. A coefficient a_j means that one more
   unit of feature j, the others being fixed, multiplies the odds p / (1 - p) of "pay above the
   threshold" by exp(a_j). For a present/absent field (a contract type, a category, a language) the
   unit is "present"; for experience and education, which the model standardises, the coefficient
   is divided by the training standard deviation, so the unit is one more year of experience, or one
   more year of study after the baccalaureate (the education level is coded as Bac+N).
   Text (TF-IDF) features have no natural unit and keep only their direction (point 2).

Writes data/models/salary_explanation.json and two figures in data/models/figures/.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

import config  # noqa: E402
from src.models.train_salary import NUMERIC, SalaryMix, bracket_of, load_jobs  # noqa: E402

GROUPS = {
    "Job title": ["title"],
    "Description": ["description"],
    "Experience asked": ["experience_min_years", "experience_missing"],
    "Education asked": ["education_level", "education_missing"],
    "Description length": ["log_desc_len"],
    "Job category": ["categories"],
    "Region": ["region"],
    "Contract types": ["employment_types"],
    "Languages": ["languages"],
}
BLOCK_NAMES = {"title": "title", "desc": "description", "num": "", "categories": "category",
               "employment_types": "contract", "languages": "language", "region": "region"}
REPEATS = 3
TOP = 15
THRESHOLDS = ["pay >= 1000", "pay >= 1500", "pay >= 2000"]
ODDS_BLOCKS = ("employment_types", "categories", "languages", "region", "num")
UNITS = {"experience_min_years": "one more year of experience asked",
         "education_level": "one more year of study asked (Bac+N)",
         "experience_missing": "experience not stated", "education_missing": "education not stated",
         "log_desc_len": "description e = 2.7 times longer"}
OUT_JSON = config.MODEL_DIR / "salary_explanation.json"
FIG_DIR = config.MODEL_DIR / "figures"


def permutation_importance(labeled, y, groups):
    rows = []
    for fold, (train_idx, val_idx) in enumerate(GroupKFold(n_splits=5).split(labeled, y, groups)):
        model = SalaryMix().fit(labeled.iloc[train_idx], y[train_idx])
        val = labeled.iloc[val_idx].reset_index(drop=True)
        base = model.predict(val)
        base_acc, base_w1 = (base == y[val_idx]).mean(), (np.abs(base - y[val_idx]) <= 1).mean()
        for name, cols in GROUPS.items():
            for rep in range(REPEATS):
                shuffled = val.copy()
                order = np.random.default_rng(100 * fold + rep).permutation(len(val))
                shuffled[cols] = val[cols].iloc[order].to_numpy()       # same rows shuffled for all its columns
                pred = model.predict(shuffled)
                rows.append({"fold": fold, "group": name,
                             "accuracy_drop": float(base_acc - (pred == y[val_idx]).mean()),
                             "within_one_drop": float(base_w1 - (np.abs(pred - y[val_idx]) <= 1).mean())})
        print(f"  permutation importance: fold {fold + 1}/5 done")
    summary = {}
    for name in GROUPS:
        acc = [r["accuracy_drop"] for r in rows if r["group"] == name]
        w1 = [r["within_one_drop"] for r in rows if r["group"] == name]
        summary[name] = {"accuracy_drop": float(np.mean(acc)), "accuracy_drop_sd": float(np.std(acc)),
                         "within_one_drop": float(np.mean(w1))}
    return dict(sorted(summary.items(), key=lambda kv: -kv[1]["accuracy_drop"]))


def odds_ratios(model, labeled):
    """exp(coefficient) of the three 'pay above' models, per natural unit (see the module docstring)."""
    names = model.features.get_feature_names_out()
    coef = np.vstack([m.coef_[0] for m in model.thresholds])          # (3 thresholds, features)
    scale = dict(zip(NUMERIC, model.features.named_transformers_["num"].named_steps["scale"].scale_))
    present = np.asarray((model.features.transform(labeled) != 0).sum(axis=0)).ravel()
    rows = []
    for j, name in enumerate(names):
        block, _, value = name.partition("__")
        if block not in ODDS_BLOCKS:
            continue
        per_unit = coef[:, j] / scale[value] if block == "num" else coef[:, j]
        rows.append({"block": BLOCK_NAMES.get(block, block) or "numeric", "feature": value,
                     "unit": UNITS.get(value, "present"), "postings_with_it": int(present[j]),
                     **{t: float(np.exp(c)) for t, c in zip(THRESHOLDS, per_unit)},
                     "geometric_mean": float(np.exp(per_unit.mean()))})
    return sorted(rows, key=lambda r: r["geometric_mean"])


def pay_directions(labeled, y):
    model = SalaryMix().fit(labeled, y)
    odds = odds_ratios(model, labeled)
    names = model.features.get_feature_names_out()
    coef = np.mean([m.coef_[0] for m in model.thresholds], axis=0)
    features = []
    for name, c in zip(names, coef):
        block, _, value = name.partition("__")
        features.append({"block": block, "feature": value, "label": f"{BLOCK_NAMES.get(block, block)}: {value}".strip(": "),
                         "coefficient": float(c)})
    by_block = {}
    for f in features:
        by_block.setdefault(f["block"], []).append(f)
    out = {}
    for block, items in by_block.items():
        items.sort(key=lambda f: f["coefficient"])
        out[block] = {"lowers_pay": items[:TOP], "raises_pay": items[::-1][:TOP]}
    numeric = {f["feature"]: f["coefficient"] for f in by_block.get("num", [])}
    return out, numeric, features, odds


def plot_importance(summary):
    names = list(summary)[::-1]
    vals = [summary[n]["accuracy_drop"] * 100 for n in names]
    errs = [summary[n]["accuracy_drop_sd"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(names, vals, xerr=errs, color="#4C78A8", capsize=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Loss of exact-bracket accuracy when the group is shuffled (points)")
    ax.set_title("What the salary model relies on (held-out postings)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "salary_feature_importance.png", dpi=160)
    plt.close(fig)


def plot_words(features):
    words = [f for f in features if f["block"] in ("title", "desc", "categories")]
    words.sort(key=lambda f: f["coefficient"])
    picked = words[:12] + words[-12:]
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["#E45756" if f["coefficient"] < 0 else "#54A24B" for f in picked]
    ax.barh([f["label"] for f in picked], [f["coefficient"] for f in picked], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Pay direction (average coefficient of the 'pay above' models)")
    ax.set_title("Linked to a lower (red) or higher (green) bracket")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "salary_pay_words.png", dpi=160)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    jobs = load_jobs()
    labeled = jobs[jobs["salary_kind"] == "bracket"].reset_index(drop=True)
    y = labeled["salary_min"].map(bracket_of).to_numpy()
    groups = labeled["company_key"].to_numpy()

    summary = permutation_importance(labeled, y, groups)
    blocks, numeric, features, odds = pay_directions(labeled, y)
    plot_importance(summary)
    plot_words(features)

    print("\nLoss of accuracy when a group is shuffled (points; mean over 5 folds x 3 repeats):")
    for name, s in summary.items():
        print(f"  {name:<20} exact {s['accuracy_drop'] * 100:+5.1f} (sd {s['accuracy_drop_sd'] * 100:.1f}) | "
              f"within one {s['within_one_drop'] * 100:+5.1f}")
    print("\nNumeric features (standardised; positive = higher bracket):",
          {k: round(v, 3) for k, v in numeric.items()})
    for block in ("title", "desc", "categories", "region"):
        if block in blocks:
            print(f"\n{block}: raises pay  {[f['feature'] for f in blocks[block]['raises_pay'][:10]]}")
            print(f"{block}: lowers pay  {[f['feature'] for f in blocks[block]['lowers_pay'][:10]]}")

    print("\nOdds ratios of the three 'pay above' models (fields present in at least 30 postings):")
    for r in [r for r in odds if r["postings_with_it"] >= 30 or r["block"] == "numeric"]:
        print(f"  {r['block'] + ': ' + r['feature']:<45} {r['unit']:<36} n={r['postings_with_it']:<5} "
              + " | ".join(f"{t} x{r[t]:.2f}" for t in THRESHOLDS) + f" | geo. mean x{r['geometric_mean']:.2f}")

    OUT_JSON.write_text(json.dumps({"labeled_postings": len(labeled), "permutation_importance": summary,
                                    "numeric_coefficients": numeric, "pay_directions": blocks,
                                    "odds_ratios": odds},
                                   indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {OUT_JSON}\n       {FIG_DIR / 'salary_feature_importance.png'}\n       "
          f"{FIG_DIR / 'salary_pay_words.png'}")


if __name__ == "__main__":
    main()
