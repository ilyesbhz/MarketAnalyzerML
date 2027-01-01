"""Weak supervision for seniority: a text classifier trained on the RULES' labels.

    python -m src.models.weak_seniority

The rules label every Tunisian posting for free, but they miss levels written in unusual ways.
A classifier trained on these automatic labels (thousands of postings instead of a few hundred
hand labels) can learn the words that come with each level and recognise some of the wordings the
rules miss. It is used in two ways:

  - alone;
  - as a fallback ("hybrid"): the rules decide, and the model fills in only where the rules find no
    level, and only when its probability for a level is at least a threshold.

Data kept apart, so that the scores stay honest:
  - the fresh test set (200 postings) and reposts of them (same company and title) are left out of
    training; the final scores are on its 150 random postings with the reviewed labels;
  - the hand-labeled development postings are left out of training too, and are used only to choose
    the threshold (the most accurate one; accuracy matters more than coverage).
"""
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

import config
import src.models.train_classifiers as T
from src.extraction.rules import rule_seniority

LEVELS = ["intern", "junior", "mid", "senior", "unspecified"]
THRESHOLDS = [round(t, 2) for t in np.arange(0.30, 0.96, 0.05)]
METRICS_FILE = config.MODEL_DIR / "weak_seniority_metrics.json"
PREDICTIONS_FILE = config.MODEL_DIR / "weak_seniority_predictions.csv"


def make_model(C=4.0):
    """Digits are kept as tokens: "5 ans" and "3 years" are the strongest level evidence.

    Class balancing was chosen on the development postings (the test set was not used): alone, it
    raised development accuracy from 0.839 to 0.869 and macro F1 from 0.700 to 0.785 (rules of
    19 December 2026; 0.843 to 0.869 with those of 17 December, 0.831 to 0.881 with earlier ones). Dropping the
    training postings the rules probably mislabeled (an 'unspecified' with a level word or years)
    did not help further."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(strip_accents="unicode", lowercase=True, ngram_range=(1, 3),
                                  token_pattern=r"(?u)\b\w+\b", sublinear_tf=True, min_df=2,
                                  max_features=200_000)),
        ("clf", LogisticRegression(max_iter=3000, C=C, class_weight="balanced")),
    ])


def load_sets():
    """-> (weakly labeled training postings, hand-labeled development postings, fresh test postings)."""
    jobs = pd.read_csv(config.JOBS_CLEAN_CSV, dtype=str)
    jobs = jobs[jobs["is_duplicate"].fillna("False") != "True"]
    jobs = jobs.fillna({"title": "", "description": "", "company_key": ""})
    jobs = jobs[jobs["description"].str.len() >= 100].copy()

    texts = jobs[["job_id", "description"]]
    fresh, _ = T._load("fresh_reviewed", texts)
    test = T._rows(fresh[fresh["sample"] == "random"], "seniority")
    dev = T._rows(T._development(set(fresh["job_id"]), texts), "seniority")

    key = jobs["company_key"].str.lower() + "||" + jobs["title"].str.lower().str.strip()
    fresh_keys = set(key[jobs["job_id"].isin(set(fresh["job_id"]))])
    held_out = set(fresh["job_id"]) | set(dev["job_id"])
    train = jobs[~jobs["job_id"].isin(held_out) & ~key.isin(fresh_keys)].copy()
    train["text"] = train["title"] + "\n" + train["description"]
    train["label"] = [rule_seniority(t, d) for t, d in zip(train["title"], train["description"])]
    return train.reset_index(drop=True), dev, test


def hybrid(rules, proba, classes, threshold):
    """Rules first; the model's most likely level only where the rules say 'unspecified'."""
    levels = [i for i, c in enumerate(classes) if c != "unspecified"]
    best = np.asarray(classes)[np.asarray(levels)[proba[:, levels].argmax(axis=1)]]
    confident = proba[:, levels].max(axis=1) >= threshold
    return np.where((np.asarray(rules) == "unspecified") & confident, best, rules)


def scores(y, pred):
    return {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro", zero_division=0)}


def recall_per_level(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return {lvl: {"postings": int((y == lvl).sum()),
                  "recall": float((pred[y == lvl] == lvl).mean()) if (y == lvl).any() else None}
            for lvl in LEVELS}


def diff_ci(y, a, b, n=4000, seed=0):
    """95% bootstrap interval of accuracy(a) - accuracy(b) on the same postings."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y, a, b))
    d = [(a[i] == y[i]).mean() - (b[i] == y[i]).mean() for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def choose_threshold(model, dev):
    """The threshold with the best development accuracy (ties: the higher, more cautious one)."""
    proba = model.predict_proba(dev["text"])
    rows = []
    for t in THRESHOLDS:
        pred = hybrid(dev["rules_seniority"], proba, model.classes_, t)
        rows.append({"threshold": t, **scores(dev["seniority"], pred)})
    best = max(rows, key=lambda r: (round(r["accuracy"], 6), r["threshold"]))
    return best["threshold"], rows


def main():
    train, dev, test = load_sets()
    print(f"Weak training set: {len(train)} postings labeled by the rules "
          f"{train['label'].value_counts().to_dict()}")
    print(f"Development (threshold choice): {len(dev)} hand-labeled | test: {len(test)} fresh random postings")

    model = make_model().fit(train["text"], train["label"])
    threshold, curve = choose_threshold(model, dev)
    print(f"\nThreshold chosen on development postings: {threshold}")

    proba = model.predict_proba(test["text"])
    y = test["seniority"].to_numpy()
    methods = {
        "rules": test["rules_seniority"].to_numpy(),
        "weak_model_alone": model.predict(test["text"]),
        "rules_then_weak_model": hybrid(test["rules_seniority"], proba, model.classes_, threshold),
        "tfidf_on_hand_labels": T._classifier("seniority").fit(dev["text"], dev["seniority"]).predict(test["text"]),
        "majority": np.full(len(y), pd.Series(dev["seniority"]).mode()[0]),
    }
    results = {name: {**scores(y, p), "recall_per_level": recall_per_level(y, p)} for name, p in methods.items()}
    for name in ("weak_model_alone", "rules_then_weak_model"):
        results[name]["accuracy_minus_rules_ci95"] = diff_ci(y, methods[name], methods["rules"])

    print(f"\nFresh test set, {len(y)} random postings, reviewed labels")
    for name, r in results.items():
        ci = r.get("accuracy_minus_rules_ci95")
        print(f"  {name:<24} accuracy {r['accuracy']:.3f} | macro F1 {r['macro_f1']:.3f}"
              + (f" | vs rules [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""))
    print("\nRecall per level (share of each level found):")
    print(pd.DataFrame({n: {k: v["recall"] for k, v in r["recall_per_level"].items()} for n, r in results.items()})
          .round(2).to_string())

    changed = methods["rules_then_weak_model"] != methods["rules"]
    out = test[["job_id", "title", "seniority", "rules_seniority"]].assign(
        weak_model=methods["weak_model_alone"], rules_then_weak_model=methods["rules_then_weak_model"],
        weak_model_confidence=proba.max(axis=1).round(3))
    out.to_csv(PREDICTIONS_FILE, index=False, encoding="utf-8-sig")
    print(f"\nThe fallback changed {int(changed.sum())} of {len(y)} rule answers:")
    print(out[changed][["title", "seniority", "rules_seniority", "rules_then_weak_model"]].to_string(max_colwidth=50))

    METRICS_FILE.write_text(json.dumps({
        "task": "seniority, weak supervision (classifier trained on the rules' labels)",
        "weak_training_postings": len(train), "weak_label_counts": train["label"].value_counts().to_dict(),
        "development_postings": len(dev), "test_postings": len(y), "test_set": "fresh_reviewed, random part",
        "threshold": threshold, "threshold_curve_development": curve, "test": results,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved: {METRICS_FILE}\n       {PREDICTIONS_FILE}")


if __name__ == "__main__":
    main()
