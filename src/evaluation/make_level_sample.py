"""A targeted seniority test set: postings whose text mentions a level or a number of years.

    python -m src.evaluation.make_level_sample            create data/gold/level_sample_labeled.xlsx
    python -m src.evaluation.make_level_sample --score    score the rules once it is labeled
    python -m src.evaluation.make_level_sample --batch3   a third, 500-posting held-out batch (see create_batch3)
    python -m src.evaluation.make_level_sample --agreement level3 / --table level3 / --reweight   its scores

Random postings contain few junior, mid and senior posts (11 'mid' among 150), so the recall of each
level has very wide intervals. This sheet draws 120 never-labeled postings among those whose text
contains a level word or a number of years, where those posts are. It is a TEST set: label it with its
Legend, without looking at predictions, and do not tune the rules on it.

Because the postings are selected for their wording, the sample measures recall and precision PER
LEVEL; it does not estimate overall accuracy on the market (use the random fresh postings for that).
The score also pools it with the 150 random fresh postings, which are held out as well.
Reposts of an already labeled posting (same company and title) are left out. Existing files are never
overwritten.
"""
import argparse
import re

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

import config
from src.evaluation.make_fresh_review import LEVEL_SHOWN, YEARS
from src.evaluation.make_test_sample import BOLD, BORDER, FILL, FONT
from src.evaluation.score_gold import labels_path, load_gold
from src.extraction.rules import rule_seniority

N, SEED, PREFIX = 120, 2027, "level"
LEVELS = ["intern", "junior", "mid", "senior"]
COLUMNS = {"#": 5, "job_id": 11, "title": 42, "company": 24, "description": 120, "seniority": 14,
           "review_note": 40, "tools": 4, "remote": 4}
LEGEND = [
    ("How to label", "Fill seniority on EVERY row (dropdown), using ONLY what the title and description say. "
                     "Do not open predictions, the website, the database or the Tanitjobs page while labeling."),
    ("seniority = intern", "stage, stagiaire, PFE, alternance."),
    ("seniority = junior", "junior, débutant, jeune diplômé, or under 2 years of experience asked."),
    ("seniority = mid", "2 to under 5 years asked."),
    ("seniority = senior", "the word senior, or 5 years or more asked."),
    ("seniority = unspecified", "No level word and no number of years asked. Also when both beginners and experienced "
                                "people are welcome."),
    ("range of years", "Use the lower number: '2 à 5 ans' = mid, '1 à 3 ans' = junior."),
    ("NOT evidence", "The 'Expérience' field of the Tanitjobs information box (not in this sheet). 'Débutants "
                     "acceptés' alone (it opens the post to beginners, it does not describe it). 'Confirmé', "
                     "'expérimenté', 'expérience exigée' alone. A company's age ('plus de 40 ans de savoir-faire') "
                     "or a person's age ('âgée de 25 ans minimum'). The type of job (a technician is not junior by "
                     "itself)."),
    ("Not sure", "Choose the best answer and write why in review_note."),
]


LABELED_SETS = ("gold", "expanded", "test", "fresh", "level", "level2")
# unlabeled postings read while the seniority rules were developed (their wording guided a rule change, or
# they were read to check one): development data, never drawn into a test set
READ_DURING_DEV = config.GOLD_DIR / "read_during_rule_dev.csv"


def seen_elsewhere():
    """job_ids outside the labeled sheets that must not enter a test set: the active-learning sheet and the
    postings read during rule development."""
    ids = set()
    for path in (config.GOLD_DIR / "active_sample.csv", READ_DURING_DEV):
        if path.exists():
            ids |= set(pd.read_csv(path, dtype={"job_id": str})["job_id"])
    return ids


def pick(n=N, seed=SEED, exclude=LABELED_SETS, extra=frozenset()):
    df = pd.read_csv(config.JOBS_CLEAN_CSV, dtype={"job_id": str})
    df["key"] = (df["company_key"].fillna("") + "|"
                 + df["title"].fillna("").str.lower().str.replace(r"\W+", " ", regex=True).str.strip())
    labeled = set(extra)
    for prefix in exclude:
        if labels_path(prefix).exists() or labels_path(prefix).with_suffix(".csv").exists():
            labeled |= set(load_gold(prefix)[0]["job_id"])
    pool = df[~df["is_duplicate"] & ~df["low_quality_desc"] & ~df["key"].isin(set(df.loc[df["job_id"].isin(labeled), "key"]))]
    text = pool["title"].fillna("") + "\n" + pool["description"].fillna("")
    pool = pool[text.map(lambda s: bool(re.search(LEVEL_SHOWN, s) or re.search(YEARS, s)))]
    return pool.sample(frac=1, random_state=seed).drop_duplicates("key").head(n).reset_index(drop=True)


def create(prefix=PREFIX, picked=None):
    out = labels_path(prefix)
    if out.exists():
        raise SystemExit(f"{out} already exists: not overwritten, it may contain hand labels.")
    picked = pick() if picked is None else picked
    wb = Workbook()
    ws = wb.active
    ws.title = "Labels"
    names = list(COLUMNS)
    ws.append(names)
    for i, r in enumerate(picked.itertuples(), 1):
        description = "\n".join(line.strip() for line in str(r.description).splitlines() if line.strip())
        ws.append([{"#": i, "job_id": r.job_id, "title": r.title, "company": r.company,
                    "description": description}.get(n, "") for n in names])
        for n in ("title", "company", "description"):          # a leading '=' must stay text
            ws.cell(i + 1, names.index(n) + 1).data_type = "s"
        ws.row_dimensions[i + 1].height = 220
    for c, n in enumerate(names, 1):
        letter = ws.cell(1, c).column_letter
        ws.column_dimensions[letter].width = COLUMNS[n]
        ws.column_dimensions[letter].hidden = n in ("tools", "remote")   # kept empty for the common loader
        if n == "seniority":
            dv = DataValidation(type="list", formula1='"intern,junior,mid,senior,unspecified"', allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{letter}2:{letter}{ws.max_row}")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font, cell.border = FONT, BORDER
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    for cell in ws[1]:
        cell.font, cell.fill = BOLD, FILL
        cell.alignment = Alignment(vertical="center", horizontal="center")
    ws.freeze_panes = "C2"
    wl = wb.create_sheet("Legend")
    for row in LEGEND:
        wl.append(row)
    wl.column_dimensions["A"].width, wl.column_dimensions["B"].width = 26, 120
    for a, b in wl.iter_rows():
        a.font, b.font = Font(name="Arial", size=10, bold=True), FONT
        a.alignment = b.alignment = Alignment(vertical="top", wrap_text=True)
    wb.save(out)
    print(f"Saved {len(picked)} postings to {out}")


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def labeled_with_rules(prefix, random_only=False):
    df, _ = load_gold(prefix)
    if random_only:
        df = df[df["sample"] == "random"]
    jobs = pd.read_csv(config.JOBS_CLEAN_CSV, dtype={"job_id": str}, usecols=["job_id", "title", "description"])
    df = df.drop(columns=[c for c in ("title", "description") if c in df]).merge(jobs, on="job_id", how="left")
    df = df[df["seniority"].isin(LEVELS + ["unspecified"])]
    df["rules"] = [rule_seniority(t, d) for t, d in zip(df["title"].fillna(""), df["description"].fillna(""))]
    return df


def score():
    level = labeled_with_rules(PREFIX)
    if len(level) == 0:
        raise SystemExit("No labeled rows yet in the level sample.")
    fresh = labeled_with_rules("fresh_reviewed", random_only=True)
    for name, df in (("targeted sample", level), ("targeted + 150 random fresh postings", pd.concat([level, fresh]))):
        print(f"\n{name}: {len(df)} postings {df['seniority'].value_counts().to_dict()}")
        for lvl in LEVELS:
            true, said = df["seniority"] == lvl, df["rules"] == lvl
            k = int((true & said).sum())
            lo, hi = wilson(k, int(true.sum()))
            print(f"  {lvl:<7} recall {k}/{int(true.sum())} [{lo:.2f}-{hi:.2f}] | precision {k}/{int(said.sum())}")


def level_table(prefix="level2"):
    """Per-level recall (95% Wilson interval) and precision of the rules and of the LLM
    (config.OLLAMA_MODEL, from llm_extract --gold --set <prefix>) on a labeled targeted set.
    Writes data/models/<prefix>_seniority_table.json."""
    import json
    from sklearn.metrics import f1_score
    from src.evaluation.score_gold import predictions_path
    df = labeled_with_rules(prefix)
    pred = pd.read_csv(predictions_path(prefix), dtype=str)[["job_id", "seniority_llm", "model"]]
    df = df.merge(pred, on="job_id", how="left")
    if df["seniority_llm"].isna().any():
        raise SystemExit(f"LLM predictions missing: python -m src.extraction.llm_extract --gold --set {prefix}")
    y = df["seniority"].to_numpy()
    out = {"set": prefix, "postings": len(df), "llm_model": df["model"].iloc[0], "levels": {}}
    print(f"{prefix}: {len(df)} postings | LLM = {out['llm_model']}")
    print(f"{'level':<12}{'n':>4}  {'rules recall [95% CI]':<26}{'rules prec.':<13}{'LLM recall [95% CI]':<26}{'LLM prec.'}")
    for lvl in LEVELS + ["unspecified"]:
        row = {"postings": int((y == lvl).sum())}
        cells = []
        for name, col in (("rules", "rules"), ("llm", "seniority_llm")):
            p = df[col].to_numpy()
            k, n, m = int(((y == lvl) & (p == lvl)).sum()), int((y == lvl).sum()), int((p == lvl).sum())
            lo, hi = wilson(k, n)
            row[name] = {"found": k, "recall": k / n if n else None, "ci95": [lo, hi], "said": m,
                         "precision": k / m if m else None}
            cells += [f"{k}/{n} = {k / max(n, 1):.2f} [{lo:.2f}-{hi:.2f}]", f"{k}/{m}"]
        out["levels"][lvl] = row
        print(f"{lvl:<12}{row['postings']:>4}  {cells[0]:<26}{cells[1]:<13}{cells[2]:<26}{cells[3]}")
    for name, col in (("rules", "rules"), ("llm", "seniority_llm")):
        p = df[col].to_numpy()
        out[name] = {"accuracy": float((p == y).mean()), "macro_f1": f1_score(y, p, average="macro", zero_division=0)}
        print(f"{name}: accuracy {out[name]['accuracy']:.3f} | macro F1 {out[name]['macro_f1']:.3f}")
    path = config.MODEL_DIR / f"{prefix}_seniority_table.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Saved: {path}")


def agreement(prefix="level2"):
    """Agreement between the author's blind labels (<prefix>_blind) and the LLM annotator's labels
    (data/gold/<prefix>_claude_labels.csv) on the same postings: Cohen's kappa and the disagreements."""
    from sklearn.metrics import cohen_kappa_score
    human, _ = load_gold(f"{prefix}_blind")
    human = human[human["seniority"].isin(LEVELS + ["unspecified"])]
    if human.empty:
        raise SystemExit(f"{prefix}_blind_sample_labeled.xlsx has no labels yet.")
    llm = pd.read_csv(config.GOLD_DIR / f"{prefix}_claude_labels.csv", dtype=str)
    if "annotator" not in llm.columns:      # level3 was split between two annotators, level2 was not
        llm["annotator"] = "-"
    m = human[["job_id", "title", "seniority", "review_note"]].merge(
        llm[["job_id", "seniority", "evidence", "uncertain", "annotator"]], on="job_id", suffixes=("_author", "_llm"))
    same = m["seniority_author"] == m["seniority_llm"]
    kappa = cohen_kappa_score(m["seniority_author"], m["seniority_llm"])
    print(f"{len(m)} postings labeled by both | raw agreement {same.mean():.3f} | Cohen's kappa {kappa:.3f}")
    for name, g in m.groupby("annotator"):
        if m["annotator"].nunique() > 1:
            print(f"  annotator {name}: {len(g)} postings | agreement "
                  f"{(g['seniority_author'] == g['seniority_llm']).mean():.3f} | "
                  f"kappa {cohen_kappa_score(g['seniority_author'], g['seniority_llm']):.3f}")
    print(pd.crosstab(m["seniority_author"], m["seniority_llm"], rownames=["author"], colnames=["LLM annotator"]).to_string())
    print(f"\n{int((~same).sum())} disagreements to review:")
    for r in m[~same].itertuples():
        print(f"  {r.job_id} | {r.title[:55]} | author {r.seniority_author} | LLM {r.seniority_llm} ({r.evidence})"
              + (f" [annotator {r.annotator}]" if r.annotator != "-" else ""))


def create_batch2(n=500, blind=100, seed=2028):
    """Second targeted batch: level2 (all postings, labeled by an LLM annotator) and level2_blind
    (a random subset the author labels independently, to measure the annotator's agreement)."""
    picked = pick(n=n, seed=seed, exclude=LABELED_SETS)
    create("level2", picked)
    create("level2_blind", picked.sample(n=blind, random_state=seed).reset_index(drop=True))


def create_batch3(n=500, blind=100, seed=2029):
    """Third targeted batch (17 December 2026), drawn after the rules were changed using the 500 level2
    postings, to score the current rules on postings nobody has labeled or read: every labeled sheet, the
    active-learning sheet, the postings read during rule development and the reposts of all of them are
    left out. level3 is labeled by an LLM annotator and level3_blind (a random 100) by the author, as for
    level2."""
    picked = pick(n=n, seed=seed, exclude=LABELED_SETS, extra=seen_elsewhere())
    if len(picked) < n:
        raise SystemExit(f"Only {len(picked)} postings left in the pool.")
    create("level3", picked)
    create("level3_blind", picked.sample(n=blind, random_state=seed).reset_index(drop=True))


def reweighted(prefix="level3"):
    """level3 was drawn AFTER active learning had labeled (and so taken out of the pool) most of the postings
    where the rules and CamemBERT disagree, the postings the rules most often get wrong: it measures the rules
    on the 'agree' part of the targeted pool only. Weight the two parts back to their share of the pool:
    the 'agree' part scored on level3, the 'disagree' part on the active-learning labels. Done for the rules
    as they were at the query (the pool's stored answers) and as they are now; the rules were changed using
    those active-learning labels, so the current rules' 'disagree' score is in-sample (an upper bound)."""
    import json
    jobs = pd.read_csv(config.JOBS_CLEAN_CSV, dtype={"job_id": str},
                       usecols=["job_id", "title", "description", "is_duplicate", "low_quality_desc"])
    pool = pd.read_csv(config.MODEL_DIR / "active_learning_pool.csv", dtype={"job_id": str}).merge(jobs, on="job_id")
    text = pool["title"].fillna("") + "\n" + pool["description"].fillna("")
    pool = pool[~pool["is_duplicate"] & ~pool["low_quality_desc"]
                & text.map(lambda s: bool(re.search(LEVEL_SHOWN, s) or re.search(YEARS, s)))]   # as pick()
    pool = pool.rename(columns={"rules": "query_rules"})
    hard_ids = set(pool.loc[pool["query_rules"] != pool["camembert"], "job_id"])
    al = pd.read_csv(config.GOLD_DIR / "active_labels.csv", dtype={"job_id": str})[["job_id", "seniority"]]
    hard = pool[pool["job_id"].isin(hard_ids)].merge(al, on="job_id")
    hard["rules"] = [rule_seniority(t, d) for t, d in zip(hard["title"].fillna(""), hard["description"].fillna(""))]
    test = labeled_with_rules(prefix).merge(pool[["job_id", "query_rules"]], on="job_id")
    easy = test[~test["job_id"].isin(hard_ids)]
    w = len(hard_ids) / len(pool)
    out = {"set": prefix, "pool": int(len(pool)), "disagree_in_pool": len(hard_ids), "disagree_share": w,
           "disagree_in_set": int(test["job_id"].isin(hard_ids).sum()), "disagree_labeled": int(len(hard)),
           "agree_scored": int(len(easy))}
    print(f"targeted pool {len(pool)} | rules and CamemBERT disagree on {len(hard_ids)} ({w:.1%}), "
          f"{len(hard)} of them labeled by active learning | in {prefix}: {out['disagree_in_set']} of {len(test)}")
    for name, col in [("rules at the query", "query_rules"), ("rules now", "rules")]:
        a, b = float((easy[col] == easy["seniority"]).mean()), float((hard[col] == hard["seniority"]).mean())
        est = (1 - w) * a + w * b
        se = np.sqrt((1 - w) ** 2 * a * (1 - a) / len(easy) + w ** 2 * b * (1 - b) / len(hard))
        out[name] = {"agree_part": a, "disagree_part": b, "pool_accuracy": est, "ci95": [est - 1.96 * se, est + 1.96 * se]}
        print(f"  {name:<19} agree part {a:.3f} (n {len(easy)}) | disagree part {b:.3f} (n {len(hard)}) "
              f"-> pool {est:.3f} [{est - 1.96 * se:.3f}, {est + 1.96 * se:.3f}]")
    path = config.MODEL_DIR / f"{prefix}_reweighted.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("Saved:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--batch2", action="store_true", help="create the 500-posting second batch and its blind subset")
    ap.add_argument("--batch3", action="store_true", help="create the third 500-posting batch and its blind subset")
    ap.add_argument("--agreement", nargs="?", const="level2", metavar="SET",
                    help="author's blind labels vs the LLM annotator's (level2 by default, or level3)")
    ap.add_argument("--table", metavar="SET", help="per-level table of rules and LLM on a labeled set, e.g. level2")
    ap.add_argument("--reweight", nargs="?", const="level3", metavar="SET",
                    help="pool accuracy with the active-learning 'disagree' postings weighted back (level3)")
    args = ap.parse_args()
    if args.score:
        score()
    elif args.reweight:
        reweighted(args.reweight)
    elif args.table:
        level_table(args.table)
    elif args.agreement:
        agreement(args.agreement)
    elif args.batch2:
        create_batch2()
    elif args.batch3:
        create_batch3()
    else:
        create()


if __name__ == "__main__":
    main()
