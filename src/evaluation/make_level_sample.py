"""A targeted seniority test set: postings whose text mentions a level or a number of years.

    python -m src.evaluation.make_level_sample            create data/gold/level_sample_labeled.xlsx
    python -m src.evaluation.make_level_sample --score    score the rules once it is labeled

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


def pick():
    df = pd.read_csv(config.JOBS_CLEAN_CSV, dtype={"job_id": str})
    df["key"] = (df["company_key"].fillna("") + "|"
                 + df["title"].fillna("").str.lower().str.replace(r"\W+", " ", regex=True).str.strip())
    labeled = set()
    for prefix in ("gold", "expanded", "test", "fresh"):
        labeled |= set(load_gold(prefix)[0]["job_id"])
    pool = df[~df["is_duplicate"] & ~df["low_quality_desc"] & ~df["key"].isin(set(df.loc[df["job_id"].isin(labeled), "key"]))]
    text = pool["title"].fillna("") + "\n" + pool["description"].fillna("")
    pool = pool[text.map(lambda s: bool(re.search(LEVEL_SHOWN, s) or re.search(YEARS, s)))]
    return pool.sample(frac=1, random_state=SEED).drop_duplicates("key").head(N).reset_index(drop=True)


def create():
    out = labels_path(PREFIX)
    if out.exists():
        raise SystemExit(f"{out} already exists: not overwritten, it may contain hand labels.")
    picked = pick()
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    score() if ap.parse_args().score else create()


if __name__ == "__main__":
    main()
