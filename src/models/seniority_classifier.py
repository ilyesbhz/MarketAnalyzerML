"""A learned seniority classifier trained on the hand labels, tested on the 500 held-out postings.

    python -m src.models.seniority_classifier

Training: every hand-labeled posting outside the 500-posting test set (development postings, the 200
fresh postings, the first 120 targeted postings): about 550 labels. Test: the 500 targeted postings of
level2 (drawn after the last rule change), scored once. Postings labeled 'manager' are left out.

Models (all offline, scikit-learn):
  - word TF-IDF (1-3 grams, digits kept) + class-balanced logistic regression;
  - character TF-IDF (2-5 grams within words), robust to spelling variants (debutant(e)s, diplome(e));
  - each on the full text and on "experience sentences" only: the title plus every sentence that
    mentions experience, years or a level word (feature engineering: it removes most of the noise);
  - weak + hand labels: the rules' labels on ~7,000 other postings plus the hand labels (weight 5);
  - hybrid: the rules decide, and the best model replaces their answer only when its probability
    reaches a threshold, chosen by 5-fold cross-validation on the training labels only.
The rules and the local LLM (qwen3.5:4b) are scored on the same 500 postings.

Writes data/models/seniority_classifier_metrics.json.
"""
import json
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

import config
import src.models.train_classifiers as T
import src.models.weak_seniority as W
from src.evaluation.make_level_sample import LEVELS, labeled_with_rules, wilson
from src.evaluation.score_gold import predictions_path
from src.extraction.rules import rule_seniority

CLASSES = LEVELS + ["unspecified"]
CUE = re.compile(r"(?i)exp[ée]ri|\bans?\b|ann[ée]es?|\byears?\b|\bstag|\bpfe\b|alternan|junior|senior|d[ée]butant|"
                 r"dipl[ôo]m|confirm[ée]|entry|graduate|intern\b|internship|apprenti|profil|niveau|\bmin(imum)?\b")
THRESHOLDS = [round(t, 2) for t in np.arange(0.5, 0.96, 0.05)]
OUT = config.MODEL_DIR / "seniority_classifier_metrics.json"


def cue_text(title, description):
    parts = re.split(r"(?<=[.!?;•\n])\s+|\n+|\s[-–•✔✓▪►]\s", str(description))
    return title + "\n" + " | ".join(dict.fromkeys(" ".join(p.split()) for p in parts if CUE.search(p)))


def frame(df):
    df = df.copy()
    df["title"], df["description"] = df["title"].fillna(""), df["description"].fillna("")
    df["full"] = df["title"] + "\n" + df["description"]
    df["cue"] = [cue_text(t, d) for t, d in zip(df["title"], df["description"])]
    df["rules"] = [rule_seniority(t, d) for t, d in zip(df["title"], df["description"])]
    return df[["job_id", "title", "description", "full", "cue", "rules", "seniority"]]


def load():
    jobs = pd.read_csv(config.JOBS_CLEAN_CSV, dtype={"job_id": str}, usecols=["job_id", "title", "description"])
    test = frame(labeled_with_rules("level2"))
    weak, dev, _ = W.load_sets()
    fresh, _ = T._load("fresh_reviewed", jobs[["job_id", "description"]])
    hand = pd.concat([dev, T._rows(fresh, "seniority"), labeled_with_rules("level")], ignore_index=True)
    hand = hand.drop(columns=[c for c in ("title", "description") if c in hand]).merge(jobs, on="job_id", how="left")
    hand = frame(hand[hand["seniority"].isin(CLASSES)]).drop_duplicates("job_id")
    hand = hand[~hand["job_id"].isin(test["job_id"])].reset_index(drop=True)
    weak = weak[~weak["job_id"].isin(set(test["job_id"]) | set(hand["job_id"]))]
    weak = frame(weak.assign(seniority=weak["label"]))
    return hand, weak, test


def vectorizer(kind):
    if kind == "word":
        return TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 3), token_pattern=r"(?u)\b\w+\b",
                               sublinear_tf=True, min_df=2)
    return TfidfVectorizer(strip_accents="unicode", analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True,
                           min_df=2, max_features=150_000)


class Classifier:
    def __init__(self, kind, field, C=4.0):
        self.kind, self.field, self.C = kind, field, C

    def fit(self, df, weight=None):
        self.vec = vectorizer(self.kind)
        X = self.vec.fit_transform(df[self.field])
        self.clf = LogisticRegression(max_iter=4000, C=self.C, class_weight="balanced")
        self.clf.fit(X, df["seniority"], sample_weight=weight)
        return self

    def proba(self, df):
        p = self.clf.predict_proba(self.vec.transform(df[self.field]))
        out = np.zeros((len(df), len(CLASSES)))
        for j, c in enumerate(self.clf.classes_):
            out[:, CLASSES.index(c)] = p[:, j]
        return out

    def predict(self, df):
        return np.asarray(CLASSES)[self.proba(df).argmax(axis=1)]


def hybrid(rules, proba, threshold):
    """The rules' answer, unless the model gives another class at least `threshold` probability."""
    best = np.asarray(CLASSES)[proba.argmax(axis=1)]
    return np.where((proba.max(axis=1) >= threshold) & (best != rules), best, rules)


def choose_threshold(make, hand):
    """5-fold cross-validation on the training labels only: the most accurate threshold."""
    proba = np.zeros((len(hand), len(CLASSES)))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(hand, hand["seniority"]):
        proba[va] = make().fit(hand.iloc[tr]).proba(hand.iloc[va])
    rows = {t: accuracy_score(hand["seniority"], hybrid(hand["rules"].to_numpy(), proba, t)) for t in THRESHOLDS}
    rules_acc = accuracy_score(hand["seniority"], hand["rules"])
    best = max(rows, key=lambda t: (round(rows[t], 6), t))
    return best, rows[best], rules_acc


def scores(y, p):
    out = {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", zero_division=0), "levels": {}}
    for lvl in CLASSES:
        k, n, m = int(((y == lvl) & (p == lvl)).sum()), int((y == lvl).sum()), int((p == lvl).sum())
        lo, hi = wilson(k, n)
        out["levels"][lvl] = {"recall": k / n if n else None, "ci95": [lo, hi], "precision": k / m if m else None,
                              "found": k, "postings": n, "said": m}
    return out


def diff_ci(y, a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = [(a[i] == y[i]).mean() - (b[i] == y[i]).mean() for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def main():
    hand, weak, test = load()
    print(f"Training: {len(hand)} hand labels {hand['seniority'].value_counts().to_dict()} "
          f"+ {len(weak)} rule-labeled postings | test: {len(test)} held-out postings")
    y, rules = test["seniority"].to_numpy(), test["rules"].to_numpy()
    llm = test[["job_id"]].merge(pd.read_csv(predictions_path("level2"), dtype=str)[["job_id", "seniority_llm"]],
                                 on="job_id", how="left")["seniority_llm"].to_numpy()
    preds = {"rules": rules, "LLM qwen3.5:4b": llm}

    models = {f"{kind} TF-IDF, {field}": (lambda kind=kind, field=field: Classifier(kind, field))
              for kind in ("word", "char") for field in ("full", "cue")}
    cv = {}
    for name, make in models.items():
        preds[name] = make().fit(hand).predict(test)
        cv[name] = accuracy_score(hand["seniority"], np.concatenate([
            make().fit(hand.iloc[tr]).predict(hand.iloc[va]) for tr, va in
            StratifiedKFold(5, shuffle=True, random_state=0).split(hand, hand["seniority"])])[
            np.argsort(np.concatenate([va for _, va in StratifiedKFold(5, shuffle=True, random_state=0)
                                       .split(hand, hand["seniority"])]))])
    best_name = max(cv, key=cv.get)                               # chosen on training CV, not on the test
    print("Training-CV accuracy of the learned models:", {k: round(v, 3) for k, v in cv.items()},
          "| chosen:", best_name)

    kind, field = ("char" if best_name.startswith("char") else "word"), ("cue" if best_name.endswith("cue") else "full")
    both = pd.concat([weak, hand], ignore_index=True)
    weight = np.r_[np.ones(len(weak)), np.full(len(hand), 5.0)]
    preds[f"weak + hand labels ({kind}, {field})"] = Classifier(kind, field).fit(both, weight).predict(test)

    make_best = models[best_name]
    threshold, cv_acc, cv_rules = choose_threshold(make_best, hand)
    print(f"Hybrid threshold chosen on training CV: {threshold} (CV accuracy {cv_acc:.3f} vs rules {cv_rules:.3f})")
    preds[f"hybrid: rules + {best_name} (p >= {threshold})"] = hybrid(rules, make_best().fit(hand).proba(test), threshold)

    # the same hybrid with the weak + hand model; its threshold is also chosen on the hand labels only
    # (each fold: weak labels + the other hand folds for training, the held-back fold for scoring)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(hand, hand["seniority"]))
    proba_cv = np.zeros((len(hand), len(CLASSES)))
    for tr, va in folds:
        part = pd.concat([weak, hand.iloc[tr]], ignore_index=True)
        w = np.r_[np.ones(len(weak)), np.full(len(tr), 5.0)]
        proba_cv[va] = Classifier(kind, field).fit(part, w).proba(hand.iloc[va])
    acc_t = {t: accuracy_score(hand["seniority"], hybrid(hand["rules"].to_numpy(), proba_cv, t)) for t in THRESHOLDS}
    t2 = max(acc_t, key=lambda t: (round(acc_t[t], 6), t))
    print(f"Hybrid (weak + hand) threshold chosen on training CV: {t2} (CV accuracy {acc_t[t2]:.3f} vs rules {cv_rules:.3f})")
    full_model = Classifier(kind, field).fit(both, weight)
    preds[f"hybrid: rules + weak + hand model (p >= {t2})"] = hybrid(rules, full_model.proba(test), t2)

    results = {}
    print(f"\nTest: {len(test)} held-out postings")
    for name, p in preds.items():
        results[name] = scores(y, p)
        if name != "rules":
            results[name]["accuracy_minus_rules_ci95"] = diff_ci(y, p, rules)
        r = results[name]
        ci = r.get("accuracy_minus_rules_ci95")
        lv = " ".join(f"{l[:3]} {r['levels'][l]['recall']:.2f}/{(r['levels'][l]['precision'] or 0):.2f}" for l in LEVELS)
        print(f"  {name:<52} acc {r['accuracy']:.3f} | F1 {r['macro_f1']:.3f} | recall/precision {lv}"
              + (f" | vs rules [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""))
    OUT.write_text(json.dumps({"training_hand_labels": len(hand), "weak_labels": len(weak), "test_postings": len(test),
                               "chosen_on_training_cv": best_name, "training_cv_accuracy": cv,
                               "hybrid_threshold": threshold, "test": results}, indent=1), encoding="utf-8")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
