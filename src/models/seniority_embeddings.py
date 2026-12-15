"""Seniority with multilingual sentence embeddings, tested on the same 500 held-out postings.

    python -m src.models.seniority_embeddings

Same data as seniority_classifier (556 hand labels for training, 7,152 rule-labeled postings as weak
labels, the 500 held-out postings of level2 for the test, scored once). Instead of counting words,
each posting's "experience sentences" (title + sentences about experience, years or a level) are
turned into one vector by a pretrained multilingual sentence encoder (intfloat/multilingual-e5-base,
French / English / Arabic, up to 512 tokens), which places sentences with similar meaning close
together ("3 ans d'expérience" near "three years of experience"). A class-balanced logistic
regression is trained on these vectors:

  - embeddings, hand labels only;
  - embeddings, hand + weak labels (hand labels weighted 5 times);
  - embeddings + word TF-IDF features together, hand + weak labels;
  - hybrid: the rules decide, the best of these replaces their answer above a probability threshold
    chosen by 5-fold cross-validation on the hand labels only.

Embeddings are cached in data/models/embeddings_e5_base.npz (one vector per job_id).
Writes data/models/seniority_embeddings_metrics.json.
"""
import json

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

import config
from src.evaluation.score_gold import predictions_path
from src.models.seniority_classifier import (CLASSES, THRESHOLDS, diff_ci, hybrid, load, scores,
                                             vectorizer)

MODEL = "intfloat/multilingual-e5-base"
CACHE = config.MODEL_DIR / "embeddings_e5_base.npz"
OUT = config.MODEL_DIR / "seniority_embeddings_metrics.json"


def embed(frames):
    """job_id -> vector for every posting of the given frames, computed once and cached."""
    cache = dict(np.load(CACHE, allow_pickle=True)["items"].item()) if CACHE.exists() else {}
    todo = pd.concat(frames).drop_duplicates("job_id")
    todo = todo[~todo["job_id"].isin(cache)]
    if len(todo):
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL)
        print(f"Encoding {len(todo)} postings with {MODEL} (cached afterwards)...")
        vecs = model.encode(["query: " + t for t in todo["cue"]], batch_size=32, show_progress_bar=True,
                            normalize_embeddings=True)
        cache.update(zip(todo["job_id"], vecs))
        np.savez_compressed(CACHE, items=np.array(cache, dtype=object))
    return cache


class EmbeddingClassifier:
    def __init__(self, with_tfidf=False, C=2.0):
        self.with_tfidf, self.C = with_tfidf, C

    def _X(self, df, fit):
        E = sparse.csr_matrix(np.vstack([self.cache[j] for j in df["job_id"]]))
        if not self.with_tfidf:
            return E
        T = self.vec.fit_transform(df["cue"]) if fit else self.vec.transform(df["cue"])
        return sparse.hstack([E, T]).tocsr()

    def fit(self, df, cache, weight=None):
        self.cache = cache
        self.vec = vectorizer("word")
        self.clf = LogisticRegression(max_iter=5000, C=self.C, class_weight="balanced")
        self.clf.fit(self._X(df, True), df["seniority"], sample_weight=weight)
        return self

    def proba(self, df):
        p = self.clf.predict_proba(self._X(df, False))
        out = np.zeros((len(df), len(CLASSES)))
        for j, c in enumerate(self.clf.classes_):
            out[:, CLASSES.index(c)] = p[:, j]
        return out

    def predict(self, df):
        return np.asarray(CLASSES)[self.proba(df).argmax(axis=1)]


def main():
    hand, weak, test = load()
    cache = embed([hand, weak, test])
    print(f"Training: {len(hand)} hand + {len(weak)} weak labels | test: {len(test)} held-out postings")
    y, rules = test["seniority"].to_numpy(), test["rules"].to_numpy()
    llm = test[["job_id"]].merge(pd.read_csv(predictions_path("level2"), dtype=str)[["job_id", "seniority_llm"]],
                                 on="job_id", how="left")["seniority_llm"].to_numpy()
    both = pd.concat([weak, hand], ignore_index=True)
    weight = np.r_[np.ones(len(weak)), np.full(len(hand), 5.0)]

    variants = {
        "embeddings, hand labels": (False, False),
        "embeddings, hand + weak labels": (False, True),
        "embeddings + TF-IDF, hand + weak labels": (True, True),
    }
    preds, models, folds = {"rules": rules, "LLM qwen3.5:4b": llm}, {}, \
        list(StratifiedKFold(5, shuffle=True, random_state=0).split(hand, hand["seniority"]))
    cv = {}
    for name, (with_tfidf, use_weak) in variants.items():
        models[name] = (EmbeddingClassifier(with_tfidf).fit(both, cache, weight) if use_weak
                        else EmbeddingClassifier(with_tfidf).fit(hand, cache))
        preds[name] = models[name].predict(test)
        proba = np.zeros((len(hand), len(CLASSES)))         # cross-validated on the hand labels only
        for tr, va in folds:
            part = pd.concat([weak, hand.iloc[tr]], ignore_index=True) if use_weak else hand.iloc[tr]
            w = np.r_[np.ones(len(weak)), np.full(len(tr), 5.0)] if use_weak else None
            proba[va] = EmbeddingClassifier(with_tfidf).fit(part, cache, w).proba(hand.iloc[va])
        cv[name] = proba
        print(f"  trained: {name} (training-CV accuracy "
              f"{accuracy_score(hand['seniority'], np.asarray(CLASSES)[proba.argmax(axis=1)]):.3f})")

    best = max(cv, key=lambda n: accuracy_score(hand["seniority"], np.asarray(CLASSES)[cv[n].argmax(axis=1)]))
    acc_t = {t: accuracy_score(hand["seniority"], hybrid(hand["rules"].to_numpy(), cv[best], t)) for t in THRESHOLDS}
    t = max(acc_t, key=lambda k: (round(acc_t[k], 6), k))
    print(f"Best on training CV: {best}; hybrid threshold {t} (CV {acc_t[t]:.3f} vs rules "
          f"{accuracy_score(hand['seniority'], hand['rules']):.3f})")
    preds[f"hybrid: rules + {best} (p >= {t})"] = hybrid(rules, models[best].proba(test), t)

    results = {}
    print(f"\nTest: {len(test)} held-out postings")
    for name, p in preds.items():
        results[name] = scores(y, p)
        if name != "rules":
            results[name]["accuracy_minus_rules_ci95"] = diff_ci(y, p, rules)
        r, ci = results[name], results[name].get("accuracy_minus_rules_ci95")
        lv = " ".join(f"{l[:3]} {r['levels'][l]['recall']:.2f}/{(r['levels'][l]['precision'] or 0):.2f}"
                      for l in CLASSES[:-1])
        print(f"  {name:<58} acc {r['accuracy']:.3f} | F1 {r['macro_f1']:.3f} | {lv}"
              + (f" | vs rules [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""))
    OUT.write_text(json.dumps({"encoder": MODEL, "training_hand_labels": len(hand), "weak_labels": len(weak),
                               "test_postings": len(test), "chosen_on_training_cv": best, "hybrid_threshold": t,
                               "test": results}, indent=1), encoding="utf-8")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
