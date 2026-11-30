"""Compare local LLMs with the rules on the fresh test set (150 random jobs, reviewed labels).

    python -m src.extraction.llm_extract --gold --set fresh --model qwen3.5:4b     one run per model
    python -m src.evaluation.compare_llms

Reads every data/extracted/fresh_predictions*.csv (one file per model) and reports, per model:
seniority accuracy and macro F1 (LLM alone, and LLM only where the rules say 'unspecified'), its
'manager' answer as a management detector, tools precision / recall / F1 (tools written in the
text), parse failures and the median time per job. 95% bootstrap intervals compare each model
with the rules on seniority accuracy.
"""
import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import config
import src.models.train_classifiers as T
from src.evaluation.score_gold import tool_scores


def in_text(tools, text):
    """LLM tools that are written in the posting (the model sometimes invents or paraphrases)."""
    return [t for t in tools if re.search(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", text, re.I)]


def diff_ci(y, a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = [(a[i] == y[i]).mean() - (b[i] == y[i]).mean() for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(d, [2.5, 97.5])


def main():
    jobs = pd.read_csv(config.JOBS_CLEAN_CSV, dtype={"job_id": str}, usecols=["job_id", "description"])
    labels, _ = T._load("fresh_reviewed", jobs)
    labels = labels[labels["sample"] == "random"].reset_index(drop=True)
    y = labels["seniority"].to_numpy()
    rules = labels["rules_seniority"].to_numpy()
    manager = (labels["is_manager"].str.lower() == "yes").to_numpy()

    t = labels[["job_id", "title", "text", "tools"]].copy()
    t["pred"] = [", ".join(T.detect_tools(s)) for s in t["text"]]
    p, r, f, *_ = tool_scores(t, "pred")
    rows = [{"model": "rules", "seniority_acc": (rules == y).mean(),
             "seniority_f1": f1_score(y, rules, average="macro", zero_division=0),
             "tools_p": p, "tools_r": r, "tools_f1": f}]

    files = sorted(config.EXTRACTED_DIR.glob("fresh_predictions*.csv"))
    if not files:
        raise SystemExit("No predictions yet: python -m src.extraction.llm_extract --gold --set fresh --model <name>")
    for path in files:
        pred = pd.read_csv(path, dtype=str).fillna("")
        name = pred["model"].iloc[0] if "model" in pred and len(pred) else path.stem
        d = labels.merge(pred[["job_id", "seniority_llm", "tools_llm", "parse_failed", "seconds"]], on="job_id", how="left")
        if d["seniority_llm"].isna().any():
            print(f"skip {path.name}: not all fresh jobs were run")
            continue
        llm = d["seniority_llm"].to_numpy()
        fill = np.where(rules == "unspecified", np.where(llm == "manager", "unspecified", llm), rules)
        said_manager = llm == "manager"
        t["pred"] = [", ".join(in_text([x for x in v.split("|") if x], s)) for v, s in zip(d["tools_llm"], d["text"])]
        p, r, f, *_ = tool_scores(t, "pred")
        lo, hi = diff_ci(y, llm, rules)
        rows.append({
            "model": name, "seniority_acc": (llm == y).mean(),
            "seniority_f1": f1_score(y, llm, average="macro", zero_division=0),
            "vs_rules_ci": f"{lo:+.2f} to {hi:+.2f}", "fill_acc": (fill == y).mean(),
            "manager_p": (manager & said_manager).sum() / max(1, said_manager.sum()),
            "manager_r": (manager & said_manager).sum() / max(1, manager.sum()),
            "tools_p": p, "tools_r": r, "tools_f1": f,
            "parse_fail": int((d["parse_failed"] == "True").sum()),
            "sec_per_job": pd.to_numeric(d["seconds"]).median()})

    out = pd.DataFrame(rows).set_index("model")
    pd.set_option("display.width", 200)
    print(f"Fresh test set, {len(labels)} random jobs, reviewed labels\n")
    print(out.round(3).fillna("").to_string())
    print("\nseniority_acc: the LLM alone | fill_acc: rules, and the LLM only where the rules say 'unspecified'"
          "\nvs_rules_ci: 95% interval of (LLM - rules) seniority accuracy; an interval below 0 = worse than the rules")


if __name__ == "__main__":
    main()
