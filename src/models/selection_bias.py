"""Selection bias of the salary model: do the postings that state a bracket look like the others?

    python -m src.models.selection_bias

The salary model learns from the Tanitjobs postings that state a bracket (about one in five) and
predicts the others. If the two groups differ, the model is fitted on a population that is not the one
it is used on: selection bias (course chapter 2.1).

1. The two groups compared on the fields the model uses, and on the level found by the seniority rules.
2. How different they are, in one number: a logistic regression on the salary model's own features
   tries to tell a stating posting from a non-stating one (ROC-AUC, 5 folds grouped by company; 0.5
   means the two groups cannot be told apart). Also with the structured fields only, without the text.
3. Reweighting, the usual correction for a shift in the features: each labeled posting gets the weight
   w = P(not stated | x) / P(stated | x), from the out-of-fold probabilities of that classifier, clipped
   to [0.1, 10] and scaled to a mean of 1, so that the weighted labeled postings resemble the
   non-stating ones on these features. In the same 5-fold cross-validation as evaluate_salary:
     - the current model, scored with these weights: an estimate of its accuracy on postings like the
       non-stating ones (if pay depends on the posting's fields in the same way in both groups);
     - the same model trained with the weights, scored the same way;
   then the brackets each one predicts for the non-stating postings.
   Reweighting corrects only differences in the features. If employers who hide the salary pay
   differently for the same posting, nothing in the data shows it, and no treatment corrects it.

Writes data/models/selection_bias.json.
"""
import json
from collections import Counter

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.extraction.rules import rule_seniority
from src.models.train_salary import BRACKETS, MULTI, NUMERIC, SalaryMix, bracket_of, features, load_jobs, split_pipe

OUT = config.MODEL_DIR / "selection_bias.json"
CLIP = (0.1, 10.0)
CONTRACTS = ["SIVP", "CDI", "CDD", "Contrat al Karama", "Freelance / Indépendant", "Temps partiel", "Stage"]
LANGUAGES = ["Français", "Anglais", "Arabe"]
GREATER_TUNIS = {"Tunis", "Ariana", "Ben Arous", "La Manouba"}
LEVELS = ["intern", "junior", "mid", "senior", "unspecified"]
MIN_CATEGORY = 150                          # categories compared: those with at least this many postings


def has(values, item):
    return values.map(lambda v: item in split_pipe(v))


def describe(jobs, stated):
    """Share or mean of each field in the two groups."""
    groups = {"states a bracket": stated, "does not": ~stated}
    rows = {}

    def add(name, fn):
        rows[name] = {g: float(fn(jobs[m])) for g, m in groups.items()}

    add("postings", len)
    add("experience asked, mean years (when stated)", lambda d: d["experience_min_years"].mean())
    add("experience not stated", lambda d: d["experience_min_years"].isna().mean())
    add("education asked, mean Bac+N (when stated)", lambda d: d["education_level"].mean())
    add("education not stated", lambda d: d["education_level"].isna().mean())
    for c in CONTRACTS:
        add(f"contract: {c}", lambda d, c=c: has(d["employment_types"], c).mean())
    for lang in LANGUAGES:
        add(f"language: {lang}", lambda d, lang=lang: has(d["languages"], lang).mean())
    add("region: Greater Tunis", lambda d: d["region"].isin(GREATER_TUNIS).mean())
    add("median description length (characters)", lambda d: np.expm1(d["log_desc_len"]).median())
    for lvl in LEVELS:
        add(f"seniority (rules): {lvl}", lambda d, lvl=lvl: (d["seniority_rules"] == lvl).mean())
    counts = Counter(v for x in jobs["categories"] for v in split_pipe(x))
    gaps = {c: has(jobs.loc[stated, "categories"], c).mean() - has(jobs.loc[~stated, "categories"], c).mean()
            for c, n in counts.items() if n >= MIN_CATEGORY}
    for c in sorted(gaps, key=lambda c: -abs(gaps[c]))[:6]:
        add(f"category: {c}", lambda d, c=c: has(d["categories"], c).mean())
    return rows


def structured():
    """The salary model's features without the title and the description."""
    multi = [(c, CountVectorizer(tokenizer=split_pipe, lowercase=False, binary=True, token_pattern=None, min_df=2), c)
             for c in MULTI]
    return ColumnTransformer([("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                                ("scale", StandardScaler())]), NUMERIC), *multi])


def stated_probability(jobs, stated, make_features):
    """Out-of-fold P(the posting states a bracket), 5 folds grouped by company."""
    p = np.zeros(len(jobs))
    for tr, va in GroupKFold(n_splits=5).split(jobs, stated, jobs["company_key"]):
        model = Pipeline([("features", make_features()), ("model", LogisticRegression(max_iter=3000, C=0.5))])
        p[va] = model.fit(jobs.iloc[tr], stated[tr]).predict_proba(jobs.iloc[va])[:, 1]
    return p


def scores(y, pred, w):
    hit, near, err = pred == y, np.abs(pred - y) <= 1, np.abs(pred - y)
    return {"accuracy": float(hit.mean()), "within_one": float(near.mean()), "mae": float(err.mean()),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "weighted_accuracy": float(np.average(hit, weights=w)),
            "weighted_within_one": float(np.average(near, weights=w)),
            "weighted_mae": float(np.average(err, weights=w)),
            "weighted_macro_f1": float(f1_score(y, pred, average="macro", sample_weight=w, zero_division=0))}


def distribution(pred, weights=None):
    share = np.bincount(pred, weights=weights, minlength=len(BRACKETS))
    return {b: float(s) for b, s in zip(BRACKETS, share / share.sum())}


def main():
    jobs = load_jobs()
    jobs["seniority_rules"] = [rule_seniority(t, d) for t, d in zip(jobs["title"], jobs["description"])]
    stated = (jobs["salary_kind"] == "bracket").to_numpy()
    print(f"{len(jobs)} unique postings, {stated.sum()} state a bracket ({stated.mean():.1%})")

    rows = describe(jobs, stated)
    print("\nThe two groups:")
    for name, r in rows.items():
        a, b = r["states a bracket"], r["does not"]
        fmt = (lambda v: f"{v:,.0f}") if name.startswith(("postings", "median")) else (
            (lambda v: f"{v:.2f}") if "mean" in name else (lambda v: f"{v:.1%}"))
        print(f"  {name:<46} {fmt(a):>8} | {fmt(b):>8}")

    p_text = stated_probability(jobs, stated, lambda: features(False))
    p_fields = stated_probability(jobs, stated, structured)
    auc = {"text and fields (the salary model's features)": float(roc_auc_score(stated, p_text)),
           "structured fields only": float(roc_auc_score(stated, p_fields))}
    print("\nTelling the two groups apart (ROC-AUC, 5 folds grouped by company):", {k: round(v, 3) for k, v in auc.items()})

    labeled = jobs[stated].reset_index(drop=True)
    y = labeled["salary_min"].map(bracket_of).to_numpy()
    p = p_text[stated]
    raw = (1 - p) / p
    w = np.clip(raw, *CLIP)
    w = w / w.mean()
    weights = {"clipped_low": int((raw < CLIP[0]).sum()), "clipped_high": int((raw > CLIP[1]).sum()),
               "effective_sample_size": float(w.sum() ** 2 / (w ** 2).sum()), "postings": int(len(w)),
               "max_weight": float(w.max())}
    print(f"\nWeights: effective sample size {weights['effective_sample_size']:.0f} of {len(w)} "
          f"(clipped: {weights['clipped_low']} low, {weights['clipped_high']} high; largest {w.max():.1f})")

    folds = list(GroupKFold(n_splits=5).split(labeled, y, labeled["company_key"]))
    cv = {}
    for name, weighted in (("current model", False), ("trained with the weights", True)):
        per_fold = []
        for tr, va in folds:
            model = SalaryMix().fit(labeled.iloc[tr], y[tr], sample_weight=w[tr] if weighted else None)
            per_fold.append(scores(y[va], model.predict(labeled.iloc[va]), w[va]))
        cv[name] = {m: {"mean": float(np.mean([f[m] for f in per_fold])), "std": float(np.std([f[m] for f in per_fold])),
                        "values": [f[m] for f in per_fold]} for m in per_fold[0]}
        r = cv[name]
        print(f"  {name:<26} accuracy {r['accuracy']['mean']:.3f} | weighted {r['weighted_accuracy']['mean']:.3f} "
              f"+/- {r['weighted_accuracy']['std']:.3f} | within one: {r['within_one']['mean']:.3f}, weighted "
              f"{r['weighted_within_one']['mean']:.3f} | weighted macro F1 {r['weighted_macro_f1']['mean']:.3f}")
    a, b = cv["current model"], cv["trained with the weights"]
    comparison = {m: {"gap": b[m]["mean"] - a[m]["mean"], "std_current": a[m]["std"],
                      "folds_better": int(sum((vb < va) if "mae" in m else (vb > va)
                                              for va, vb in zip(a[m]["values"], b[m]["values"])))}
                  for m in a}

    unlabeled = jobs[~stated]
    predicted = {"stated brackets (the 1,777 labels)": distribution(y),
                 "stated brackets, reweighted": distribution(y, w)}
    for name, weighted in (("current model", False), ("trained with the weights", True)):
        model = SalaryMix().fit(labeled, y, sample_weight=w if weighted else None)
        predicted[f"{name}: predictions for the non-stating postings"] = distribution(model.predict(unlabeled))
        # the mean predicted probability of each bracket: the expected shares, comparable with the
        # reweighted labels (a single predicted bracket per posting is pulled toward the middle ones)
        mean_proba = model.predict_proba(unlabeled).mean(axis=0)
        predicted[f"{name}: mean probabilities for the non-stating postings"] = {
            b: float(s) for b, s in zip(BRACKETS, mean_proba)}
    print("\nBracket shares:")
    for name, d in predicted.items():
        print(f"  {name:<58} " + " | ".join(f"{b} {s:.1%}" for b, s in d.items()))

    OUT.write_text(json.dumps({"postings": int(len(jobs)), "stating": int(stated.sum()), "groups": rows,
                               "separability_auc": auc, "weights": weights, "cv": cv,
                               "weighted_vs_current": comparison, "bracket_shares": predicted},
                              indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
