"""Active learning for seniority: label next the postings where the rules and CamemBERT disagree.

    python -m src.models.active_learning --query     cross-fitted CamemBERT on the pool, write the sheet to label
    python -m src.models.active_learning --train     once labeled: retrain with the new labels, score on the 500

Active learning is a way of acquiring labels: the model chooses the postings whose label would teach it
the most, instead of labeling at random. Here the committee has two members, the rules and the
fine-tuned CamemBERT: where they disagree, at least one of them is wrong, and the rules' label, which is
the training label of every pool posting (weak supervision), is in doubt.

1. Query. A CamemBERT trained on the rules' label of a posting mostly repeats it on that posting, so
   its predictions on the pool (the 7,152 rule-labeled postings) are cross-fitted: the pool is split in
   two halves by company, and a model trained on the hand labels and one half predicts the other half.
2. Sample. N_DISAGREE postings drawn at random among the disagreements and, as a control, N_RANDOM
   drawn at random from the whole pool, shuffled into one sheet that shows only the title and the
   experience sentences: the labeler sees neither answer nor which group a posting comes from (the key
   is written apart, in data/models/active_learning_key.csv).
3. Labels, with the Legend of the level samples, in data/gold/active_labels.csv
   (n, job_id, seniority, evidence, uncertain).
4. Train. CamemBERT is fine-tuned as in seniority_finetune (same hand split, epoch chosen on the same 20%
   of hand labels), with the new labels added as hand labels (weight 5) in place of the rules' labels:
   none, 100 random postings, 100 disagreements, all 200 disagreements; 3 seeds each, scored on the
   500 held-out postings, with the hybrid (rules first, CamemBERT above a probability threshold chosen
   on the validation labels).

Writes data/models/active_learning_pool.csv (query), data/gold/active_sample.csv (the sheet),
data/models/active_learning_runs.jsonl (one line per finished run, so a stopped --train resumes) and
data/models/active_learning_metrics.json (results).
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, train_test_split

import config
from src.models.seniority_classifier import CLASSES, THRESHOLDS, hybrid, load, scores
from src.models.seniority_finetune import HAND_WEIGHT, SEED, fine_tune, predict_proba

N_DISAGREE, N_RANDOM, SAMPLE_SEED = 200, 100, 2026
TRAIN_SEEDS = [0, 1, 2]
POOL_OUT = config.MODEL_DIR / "active_learning_pool.csv"
KEY = config.MODEL_DIR / "active_learning_key.csv"
SHEET = config.GOLD_DIR / "active_sample.csv"
LABELS = SHEET.with_name("active_labels.csv")
OUT = config.MODEL_DIR / "active_learning_metrics.json"
RUNS = config.MODEL_DIR / "active_learning_runs.jsonl"


def data():
    hand, weak, test = load()
    company = pd.read_csv(config.JOBS_CLEAN_CSV, dtype={"job_id": str}, usecols=["job_id", "company_key"])
    weak = weak.merge(company, on="job_id", how="left")
    weak["company_key"] = weak["company_key"].fillna(weak["job_id"])
    hand_tr, hand_va = train_test_split(hand, test_size=0.2, stratify=hand["seniority"], random_state=SEED)
    return hand_tr, hand_va, weak.reset_index(drop=True), test


def query(device):
    if SHEET.exists():
        raise SystemExit(f"{SHEET} already exists: not overwritten (it may be labeled already).")
    hand_tr, hand_va, weak, _ = data()
    proba = np.zeros((len(weak), len(CLASSES)))
    for half, (fit_idx, pred_idx) in enumerate(GroupKFold(n_splits=2).split(weak, groups=weak["company_key"]), 1):
        train = pd.concat([weak.iloc[fit_idx], hand_tr], ignore_index=True)
        weights = np.r_[np.ones(len(fit_idx)), np.full(len(hand_tr), HAND_WEIGHT)]
        print(f"Half {half}: training on {len(fit_idx)} weak + {len(hand_tr)} hand, predicting {len(pred_idx)}")
        model, tok, _ = fine_tune(train, weights, hand_va, device)
        proba[pred_idx] = predict_proba(model, tok, weak["cue"].iloc[pred_idx], device)
        del model
        torch.cuda.empty_cache()
    pool = weak[["job_id", "company_key", "seniority"]].rename(columns={"seniority": "rules"})
    pool["camembert"] = np.asarray(CLASSES)[proba.argmax(axis=1)]
    pool["camembert_proba"] = proba.max(axis=1)
    pool.to_csv(POOL_OUT, index=False)
    disagree = pool[pool["rules"] != pool["camembert"]]
    print(f"Pool {len(pool)} postings: {len(disagree)} disagreements ({len(disagree) / len(pool):.1%})")
    print(pd.crosstab(disagree["rules"], disagree["camembert"]))

    rng = np.random.default_rng(SAMPLE_SEED)
    picked_d = disagree.sample(min(N_DISAGREE, len(disagree)), random_state=SAMPLE_SEED)
    rest = pool[~pool["job_id"].isin(picked_d["job_id"])]
    picked_r = rest.sample(N_RANDOM, random_state=SAMPLE_SEED)
    key = pd.concat([picked_d.assign(group="disagreement"), picked_r.assign(group="random")], ignore_index=True)
    key = key.iloc[rng.permutation(len(key))].reset_index(drop=True)
    key.insert(0, "n", np.arange(1, len(key) + 1))
    key[["n", "job_id", "group"]].to_csv(KEY, index=False)
    sheet = key[["n", "job_id"]].merge(weak[["job_id", "title", "cue"]], on="job_id", how="left")
    sheet.to_csv(SHEET, index=False, encoding="utf-8")
    print(f"Saved: {POOL_OUT}, {KEY} and the sheet to label, {SHEET} ({len(sheet)} postings)")


def summary(values):
    return {"mean": float(np.mean(values)), "std": float(np.std(values)), "values": [float(v) for v in values]}


def train(device):
    hand_tr, hand_va, weak, test = data()
    labels = pd.read_csv(LABELS, dtype={"job_id": str})
    labels = labels.merge(pd.read_csv(KEY, dtype={"job_id": str})[["job_id", "group"]], on="job_id")
    labels = labels.merge(pd.read_csv(POOL_OUT, dtype={"job_id": str})[["job_id", "rules", "camembert"]], on="job_id")
    labels = labels[labels["seniority"].isin(CLASSES)]
    who = {}
    for group, g in labels.groupby("group"):
        right_r, right_m = g["rules"] == g["seniority"], g["camembert"] == g["seniority"]
        who[group] = {"postings": int(len(g)), "rules_right": int(right_r.sum()), "camembert_right": int(right_m.sum()),
                      "both_right": int((right_r & right_m).sum()), "neither": int((~right_r & ~right_m).sum()),
                      "rules_label_wrong_share": float((~right_r).mean())}
        print(f"{group}: {who[group]}")
    disagreements = labels[labels["group"] == "disagreement"].sort_values("n")
    added = {"none": labels.iloc[0:0], "100 random postings": labels[labels["group"] == "random"],
             "100 disagreements": disagreements.head(100), "200 disagreements": disagreements}
    yt, rules = test["seniority"].to_numpy(), test["rules"].to_numpy()
    runs = {name: [] for name in added}
    if RUNS.exists():                   # each run is saved as it ends: a stopped job resumes where it was
        for line in RUNS.read_text(encoding="utf-8").splitlines():
            run = json.loads(line)
            runs[run.pop("config")].append(run)
    for name, extra in added.items():
        cue = weak[weak["job_id"].isin(extra["job_id"])][["job_id", "cue"]]
        new = extra[["job_id", "seniority"]].merge(cue, on="job_id")
        base = weak[~weak["job_id"].isin(extra["job_id"])]
        train_df = pd.concat([base, hand_tr, new], ignore_index=True)
        weights = np.r_[np.ones(len(base)), np.full(len(hand_tr) + len(new), HAND_WEIGHT)]
        for seed in TRAIN_SEEDS:
            if any(r["seed"] == seed for r in runs[name]):
                print(f"=== {name}, seed {seed}: already done")
                continue
            print(f"\n=== {name}: {len(base)} weak + {len(hand_tr)} hand + {len(new)} new, seed {seed}")
            model, tok, history = fine_tune(train_df, weights, hand_va, device, seed=seed,
                                            log=lambda m: None if "batch" in m else print(m))
            p_va = predict_proba(model, tok, hand_va["cue"], device)
            acc_t = {t: accuracy_score(hand_va["seniority"], hybrid(hand_va["rules"].to_numpy(), p_va, t))
                     for t in THRESHOLDS}
            t = max(acc_t, key=lambda k: (round(acc_t[k], 6), k))
            p_te = predict_proba(model, tok, test["cue"], device)
            alone = scores(yt, np.asarray(CLASSES)[p_te.argmax(axis=1)])
            both = scores(yt, hybrid(rules, p_te, t))
            run = {"seed": seed, "new_labels": int(len(new)), "threshold": t,
                   "best_epoch": max(history, key=lambda h: h["validation_accuracy"])["epoch"],
                   "camembert": {k: alone[k] for k in ("accuracy", "macro_f1")},
                   "hybrid": {k: both[k] for k in ("accuracy", "macro_f1")}}
            runs[name].append(run)
            with RUNS.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"config": name, **run}) + "\n")
            print(f"    CamemBERT {alone['accuracy']:.3f} / {alone['macro_f1']:.3f} | hybrid (p >= {t}) "
                  f"{both['accuracy']:.3f} / {both['macro_f1']:.3f}")
            del model
            torch.cuda.empty_cache()
    table = {name: {f"{m} {k}": summary([r[m][k] for r in rs]) for m in ("camembert", "hybrid")
                    for k in ("accuracy", "macro_f1")} for name, rs in runs.items()}
    rules_scores = scores(yt, rules)
    print(f"\nRules: {rules_scores['accuracy']:.3f} / {rules_scores['macro_f1']:.3f}")
    for name, t in table.items():
        print(f"  {name:<22} " + " | ".join(f"{k} {v['mean']:.3f} +/- {v['std']:.3f}" for k, v in t.items()))
    OUT.write_text(json.dumps({"pool": int(len(weak)), "labels": int(len(labels)), "who_is_right": who,
                               "rules": {k: rules_scores[k] for k in ("accuracy", "macro_f1")},
                               "seeds": TRAIN_SEEDS, "runs": runs, "summary": table}, indent=1), encoding="utf-8")
    print(f"Saved: {OUT}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", action="store_true")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU visible to PyTorch: install a CUDA build of torch first.")
    device = torch.device("cuda")
    if args.query:
        query(device)
    if args.train:
        train(device)


if __name__ == "__main__":
    main()
