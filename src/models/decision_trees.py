"""Pruned decision trees as readable baselines (course chapter 5: cost-complexity pruning).

    python -m src.models.decision_trees

A tree's prediction is a rule read from the root to a leaf. Each tree is grown fully, then pruned with
the cost-complexity criterion R_alpha(T) = R(T) + alpha * |leaves(T)|: alpha runs through the finite
sequence of values that nest the pruned trees, and is chosen by 5-fold cross-validation on the
training postings only. Of the alphas whose accuracy is within one standard deviation of the best, the
largest one (the smallest tree) is kept: at equal performance, the more readable tree.

1. Seniority, on the signals the hand-written rules read: the words for each level in the title and in
   the text, the number of years asked, "beginners welcome", beginners and experienced both invited, a
   manager title. The rules combine these signals by hand; the tree learns how to combine them from
   the ~550 hand labels. Scored once on the 500 held-out postings, against the rules: the unpruned
   tree, the tree with the best cross-validated accuracy (the one drawn) and the one-std tree.
2. Salary bracket, on the structured fields only (experience and education asked, with -1 when not
   stated, description length, contract types, category, region, languages): a readable baseline for
   the logistic models, in the same 5-fold cross-validation grouped by company as evaluate_salary
   (alpha chosen inside each training fold by an inner grouped cross-validation). The final model
   (SalaryMix) is also trained on these fields alone, so that the tree is compared on equal information
   and the gain brought by the text can be read apart.

Writes data/models/decision_tree_metrics.json and two figures in data/models/figures/.
"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.model_selection import GroupKFold, StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree  # noqa: E402

import config  # noqa: E402
from src.extraction import rules as R  # noqa: E402
from src.models import seniority_classifier as S  # noqa: E402
from src.models.evaluate_salary import metrics  # noqa: E402
from src.models.train_salary import BRACKETS, MULTI, SalaryMix, bracket_of, load_jobs, split_pipe  # noqa: E402

OUT = config.MODEL_DIR / "decision_tree_metrics.json"
FIG_DIR = config.MODEL_DIR / "figures"
MAX_ALPHAS = 40                      # candidate alphas tried (spread along the pruning path)
SIGNALS = ["intern word in title", "end-of-studies internship in text", "'senior' in title",
           "senior profile in text", "junior word", "'first experience'", "beginners welcome",
           "beginners and experienced invited", "manager title", "years asked (-1 = none)"]
SALARY_NUMERIC = ["experience_min_years", "education_level", "log_desc_len"]
SALARY_NAMES = {"experience_min_years": "experience asked (years)",       # -1 when not stated
                "education_level": "education asked (Bac+N)",             # -1 when not stated
                "log_desc_len": "text length (log)", "categories": "category",
                "employment_types": "contract", "languages": "language", "region": "region"}
VALUE_NAMES = {"Centres d'appels": "call centres", "Freelance / Indépendant": "freelance", "Temps partiel": "part time",
               "Stage": "internship", "Industrie": "industry", "Vente": "sales", "Ingenierie": "engineering",
               "Français": "French", "Anglais": "English", "Arabe": "Arabic"}


# ----------------------------------------------------------------------------------- pruning helpers
def candidate_alphas(make_tree, X, y):
    """Alphas of the cost-complexity path of the full tree (spread out when there are many)."""
    path = make_tree().cost_complexity_pruning_path(X, y).ccp_alphas[:-1]   # the last one leaves only the root
    alphas = np.unique(np.r_[0.0, path])
    if len(alphas) > MAX_ALPHAS:
        alphas = np.unique(np.quantile(alphas, np.linspace(0, 1, MAX_ALPHAS)))
    return alphas


def choose_alpha(alphas, cv_accuracy):
    """The largest alpha whose mean accuracy is within one standard deviation of the best one."""
    mean = np.array([np.mean(a) for a in cv_accuracy])
    std = np.array([np.std(a) for a in cv_accuracy])
    best = int(np.argmax(mean))
    ok = np.where(mean >= mean[best] - std[best])[0]
    return float(alphas[ok.max()]), {"alphas": [float(a) for a in alphas], "cv_mean": mean.tolist(),
                                     "cv_std": std.tolist(), "best_alpha": float(alphas[best])}


def size(tree):
    return {"leaves": int(tree.get_n_leaves()), "depth": int(tree.get_depth())}


# ----------------------------------------------------------------------------------------- seniority
def signals(title, description):
    """The evidence the seniority rules look at, as features (rules.rule_seniority combines it by hand)."""
    t, d = R.fold(title), R.fold(description)
    text = t + "\n" + d
    years = R.years_of_experience(text)
    cleaned = R.NO_BEGINNERS.sub("", R.BEGINNERS_OK.sub("", text))
    return [bool(R.INTERN_TITLE.search(t)), bool(R.INTERN_TEXT.search(d) and not R.NOT_INTERN.search(d)),
            bool(R.SENIOR_TITLE.search(t)), bool(R.SENIOR_TEXT.search(d)), bool(R.JUNIOR.search(cleaned)),
            bool(R.JUNIOR_WEAK.search(cleaned)), bool(R.BEGINNERS_OK.search(text)), bool(R.BOTH_LEVELS.search(text)),
            R.is_managerial(title), -1 if years is None else years]


def signal_matrix(df):
    return np.array([signals(t, d) for t, d in zip(df["title"], df["description"])], dtype=float)


def seniority():
    hand, _, test = S.load()
    X, y = signal_matrix(hand), hand["seniority"].to_numpy()
    Xt, yt = signal_matrix(test), test["seniority"].to_numpy()
    make = lambda alpha=0.0: DecisionTreeClassifier(ccp_alpha=alpha, random_state=0)  # noqa: E731
    alphas = candidate_alphas(make, X, y)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    cv = [[(make(a).fit(X[tr], y[tr]).predict(X[va]) == y[va]).mean() for tr, va in folds] for a in alphas]
    alpha, curve = choose_alpha(alphas, cv)
    rules = test["rules"].to_numpy()
    out = {"training_hand_labels": int(len(y)), "test_postings": int(len(yt)), "chosen_alpha": alpha,
           "pruning_curve": curve, "test": {"rules": S.scores(yt, rules)}}
    out["label_shares"] = {"hand labels": pd.Series(y).value_counts(normalize=True).to_dict(),
                           "test": pd.Series(yt).value_counts(normalize=True).to_dict()}
    for name, a in (("unpruned tree", 0.0), ("pruned, best CV accuracy", curve["best_alpha"]),
                    ("pruned, smallest within one std", alpha)):
        tree = make(a).fit(X, y)
        pred = tree.predict(Xt)
        i = int(np.argmin(np.abs(alphas - a)))
        out["test"][name] = {**S.scores(yt, pred), **size(tree), "training_accuracy": float(tree.score(X, y)),
                             "cv_accuracy": {"mean": float(np.mean(cv[i])), "std": float(np.std(cv[i]))},
                             "accuracy_minus_rules_ci95": S.diff_ci(yt, pred, rules),
                             "same_answer_as_rules": float((pred == rules).mean())}
        out["test"][name]["rules_text"] = export_text(tree, feature_names=SIGNALS)
        if name == "pruned, best CV accuracy":
            plot(tree, SIGNALS, list(tree.classes_), "seniority_tree.png",
                 f"Seniority: pruned tree learned from {len(y)} hand labels (alpha = {a:.4f}, best CV accuracy)")
    return out


# -------------------------------------------------------------------------------------------- salary
def salary_features():
    multi = [(c, CountVectorizer(tokenizer=split_pipe, lowercase=False, binary=True, token_pattern=None, min_df=10), c)
             for c in MULTI]
    return ColumnTransformer([("num", SimpleImputer(strategy="constant", fill_value=-1), SALARY_NUMERIC), *multi])


def salary_tree(alpha=0.0):
    return Pipeline([("features", salary_features()), ("tree", DecisionTreeClassifier(ccp_alpha=alpha, random_state=0))])


def grouped_alpha(X, y, groups):
    """Alpha chosen by a 5-fold cross-validation grouped by company, on these postings only."""
    feats = salary_features().fit(X)
    alphas = candidate_alphas(lambda: DecisionTreeClassifier(random_state=0), feats.transform(X), y)
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))
    cv = [[(salary_tree(a).fit(X.iloc[tr], y[tr]).predict(X.iloc[va]) == y[va]).mean() for tr, va in folds]
          for a in alphas]
    return choose_alpha(alphas, cv)


def readable(name):
    block, _, value = name.partition("__")
    if block == "num":
        return SALARY_NAMES[value]
    return f"{SALARY_NAMES[block]}: {VALUE_NAMES.get(value, value)}"


def structured_mix():
    """The final salary model (SalaryMix) given the same fields as the tree: its text columns removed."""
    model = SalaryMix()
    model.features.transformers = [t for t in model.features.transformers if t[0] not in ("title", "desc")]
    return model


def fold_summary(per_fold):
    return {k: {"mean": float(np.mean([f[k] for f in per_fold])), "std": float(np.std([f[k] for f in per_fold])),
                "values": [float(f[k]) for f in per_fold]} for k in per_fold[0]}


def salary():
    jobs = load_jobs()
    labeled = jobs[jobs["salary_kind"] == "bracket"].reset_index(drop=True)
    y = labeled["salary_min"].map(bracket_of).to_numpy()
    groups = labeled["company_key"].to_numpy()
    per_fold, per_fold_mix, chosen = [], [], []
    for tr, va in GroupKFold(n_splits=5).split(labeled, y, groups):       # the folds of evaluate_salary
        alpha, _ = grouped_alpha(labeled.iloc[tr], y[tr], groups[tr])
        model = salary_tree(alpha).fit(labeled.iloc[tr], y[tr])
        proba = np.zeros((len(va), len(BRACKETS)))
        proba[:, model.classes_] = model.predict_proba(labeled.iloc[va])
        m, _ = metrics(y[va], proba, model.predict(labeled.iloc[va]))
        per_fold.append({**m, **size(model.named_steps["tree"])})
        chosen.append(alpha)
        mix = structured_mix().fit(labeled.iloc[tr], y[tr])
        per_fold_mix.append(metrics(y[va], mix.predict_proba(labeled.iloc[va]), mix.predict(labeled.iloc[va]))[0])
    folds = fold_summary(per_fold)
    previous = json.loads((config.MODEL_DIR / "salary_evaluation.json").read_text(encoding="utf-8"))["results"]
    previous["salary_mix, structured fields only"] = {"folds": fold_summary(per_fold_mix)}
    versus = {}
    for name in ("salary_mix, structured fields only", "logreg (previous model)", "salary_mix"):
        ref = previous[name]["folds"]
        versus[name] = {k: {"reference_mean": ref[k]["mean"],
                            "tree_better_on_folds": int(sum((t < r) if k in ("mae_brackets", "rmse_brackets") else (t > r)
                                                            for t, r in zip(folds[k]["values"], ref[k]["values"])))}
                        for k in ("accuracy", "macro_f1", "within_one_bracket", "mae_brackets", "roc_auc_macro")}
    alpha, curve = grouped_alpha(labeled, y, groups)
    model = salary_tree(alpha).fit(labeled, y)
    names = [readable(n) for n in model.named_steps["features"].get_feature_names_out()]
    tree = model.named_steps["tree"]
    plot(tree, names, [BRACKETS[c] for c in tree.classes_], "salary_tree.png",
         f"Salary bracket: pruned tree on the structured fields, {len(y)} postings (alpha = {alpha:.4f})")
    return {"postings": int(len(y)), "alpha_per_fold": chosen, "cv": folds,
            "structured_mix_cv": previous["salary_mix, structured fields only"]["folds"], "versus": versus,
            "final_tree": {"alpha": alpha, **size(tree), "pruning_curve": curve,
                           "rules_text": export_text(tree, feature_names=names, class_names=[BRACKETS[c] for c in tree.classes_])}}


# ------------------------------------------------------------------------------------------- figures
def plot(tree, feature_names, class_names, filename, title):
    """The tree with its counts. The labels (samples, value, class) are written on the root only, which keeps the
    boxes small enough for the figure to be printed at page width."""
    leaves, depth = tree.get_n_leaves(), tree.get_depth()
    fig, ax = plt.subplots(figsize=(min(10.0, 1.25 * leaves + 1), 1.05 * (depth + 1) + 0.4))
    boxes = plot_tree(tree, feature_names=feature_names, class_names=class_names, label="root", filled=False,
                      impurity=False, rounded=True, fontsize=10, ax=ax)
    for box in boxes:          # counts recomputed from class shares print as 8.0: show them as whole numbers
        box.set_text(re.sub(r"\[[^]]*\]", lambda m: re.sub(r"(\d+)\.0\b", r"\1", m.group()), box.get_text()))
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / filename, dpi=150)
    plt.close(fig)


def main():
    sen = seniority()
    t = sen["test"]
    print(f"Seniority ({sen['training_hand_labels']} hand labels, alpha {sen['chosen_alpha']:.4f}), "
          f"test on {sen['test_postings']} held-out postings:")
    for name, r in t.items():
        extra = (f" | {r['leaves']} leaves, depth {r['depth']} | training {r['training_accuracy']:.3f} | CV "
                 f"{r['cv_accuracy']['mean']:.3f} +/- {r['cv_accuracy']['std']:.3f} | vs rules "
                 f"[{r['accuracy_minus_rules_ci95'][0]:+.3f}, {r['accuracy_minus_rules_ci95'][1]:+.3f}] | same answer "
                 f"as the rules {r['same_answer_as_rules']:.1%}") if name != "rules" else ""
        print(f"  {name:<32} accuracy {r['accuracy']:.3f} | macro F1 {r['macro_f1']:.3f}{extra}")
    print(t["pruned, best CV accuracy"]["rules_text"])

    sal = salary()
    f = sal["cv"]
    print(f"Salary ({sal['postings']} postings), 5 folds grouped by company, alpha per fold {sal['alpha_per_fold']}:")
    print("  tree: " + " | ".join(f"{k} {f[k]['mean']:.3f} +/- {f[k]['std']:.3f}" for k in
                                  ("accuracy", "macro_f1", "within_one_bracket", "mae_brackets", "roc_auc_macro",
                                   "leaves")))
    for name, v in sal["versus"].items():
        print(f"  vs {name}: " + " | ".join(f"{k} {r['reference_mean']:.3f} (tree better on {r['tree_better_on_folds']}/5)"
                                           for k, r in v.items()))
    ft = sal["final_tree"]
    print("  salary_mix on the same structured fields: " + " | ".join(
        f"{k} {sal['structured_mix_cv'][k]['mean']:.3f} +/- {sal['structured_mix_cv'][k]['std']:.3f}"
        for k in ("accuracy", "macro_f1", "within_one_bracket", "mae_brackets", "roc_auc_macro")))
    print(f"Tree on all postings: alpha {ft['alpha']:.4f}, {ft['leaves']} leaves, depth {ft['depth']}")
    print(ft["rules_text"][:3000])
    OUT.write_text(json.dumps({"seniority": sen, "salary": sal}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
