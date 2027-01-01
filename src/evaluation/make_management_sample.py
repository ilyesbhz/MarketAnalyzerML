"""Management role: the title rule against the LLM, on every posting where they disagree.

    python -m src.evaluation.make_management_sample --create      sample, the author's blind sheet, annotator files
    python -m src.evaluation.make_management_sample --agreement   annotator A against B, the author against both
    python -m src.evaluation.make_management_sample --review      sheet of the author's labels that differ from an annotator
    python -m src.evaluation.make_management_sample --merge       final labels (data/gold/management_labels.csv)
    python -m src.evaluation.make_management_sample --score       which method is right on the disagreements

The stored answers are the title rule (core.job_extraction.is_managerial) and the LLM (seniority_llm =
'manager', qwen3.5:4b). Where both give the same answer they are both right or both wrong, so only the
postings where they disagree can change which method is better. Labeling all of them gives the exact
difference over the whole database. On 28 December 2026: 407 of 9,832 postings, 282 called a manager by
the rule only and 125 by the LLM only.

Labels follow the Legend: yes / no, and 'unclear' when the text does not show whether the person runs a
team or a department. The score is reported with 'unclear' left out, counted as yes and counted as no. The
sheets show no prediction and are in random order, so a labeler cannot tell which method said what.
Fifty postings are labeled by both annotators and by the author, to measure agreement. Postings labeled or
read before (any labeled sheet, the active-learning sheet, read_during_rule_dev.csv) are flagged and also
scored apart. Existing files are never overwritten.
"""
import argparse
import json
from datetime import date

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

import config
from src.database import db
from src.evaluation.make_level_sample import LABELED_SETS, seen_elsewhere
from src.evaluation.make_test_sample import BOLD, BORDER, FILL, FONT
from src.evaluation.score_gold import labels_path, load_gold

SEED, N_OVERLAP, MAX_DESC = 2030, 50, 6000
LABELS = ("yes", "no", "unclear")
KEY_CSV = config.GOLD_DIR / "management_sample.csv"            # predictions: never shown to a labeler
META_JSON = config.GOLD_DIR / "management_sample_meta.json"
BLIND_XLSX = labels_path("management_blind")                    # the author's 50
ANNOT_DIR = config.GOLD_DIR / "management_annotation"           # annotator_<A|B>.md in, labels_<A|B>.csv out
SETTLED_CSV = config.GOLD_DIR / "management_settled.csv"        # job_id,is_manager,reason: decided by the Legend
REVIEW_XLSX = config.GOLD_DIR / "management_review.xlsx"        # the author's second look at the disagreements
FINAL_CSV = config.GOLD_DIR / "management_labels.csv"
RESULT_JSON = config.MODEL_DIR / "management_comparison.json"

LEGEND = [
    ("How to label", "Fill is_manager on EVERY row, using ONLY the title, the company and the description. "
                     "Do not open predictions, the website or the database while labeling."),
    ("yes", "The person manages a team or heads a department, a site, a shop or an agency: directeur, chef "
            "d'équipe, chef de chantier, chef d'agence, superviseur, team lead, or a 'responsable' who runs a "
            "department or a team (the description mentions a team, staff to lead, or a department to run)."),
    ("no", "Job names that only sound like it: community manager, account manager, product manager, chef de "
           "produit, chef de projet, chef de partie, chef de rang. A 'responsable' of a task, a client portfolio "
           "or a position without a team (for example a sales representative who prospects alone)."),
    ("unclear", "The title has a management word but the text does not show whether the person runs a team or "
                "a department (for example 'Responsable qualité' with no word about a team or a department). "
                "Use it only when the text really does not say."),
    ("Seniority", "Independent of seniority: a junior can be a manager, a senior expert need not be one."),
    ("Not sure", "Choose the best answer and write why in review_note."),
]

SQL = """
SELECT f.job_pk, f.source_job_id AS job_id, f.title, coalesce(c.name, '') AS company, f.description,
       e.is_managerial AS rule, (e.seniority_llm = 'manager') AS llm
FROM core.job_extraction e
JOIN core.fact_job f USING (job_pk)
LEFT JOIN core.dim_company c USING (company_id)
WHERE f.source_id = 1 AND NOT f.is_duplicate AND NOT e.parse_failed
"""


def seen_before():
    """job_ids labeled in any sheet, or read during rule development."""
    ids = seen_elsewhere()
    for prefix in LABELED_SETS + ("level3",):
        if labels_path(prefix).exists() or labels_path(prefix).with_suffix(".csv").exists():
            ids |= set(load_gold(prefix)[0]["job_id"])
    return ids


def clean(text):
    text = "\n".join(line.strip() for line in str(text or "").splitlines() if line.strip())
    return text if len(text) <= MAX_DESC else text[:MAX_DESC] + " [...]"


def write_blind_sheet(rows, out):
    wb = Workbook()
    ws = wb.active
    ws.title = "Labels"
    names = ["#", "job_id", "title", "company", "description", "is_manager", "review_note"]
    widths = [5, 11, 42, 24, 120, 14, 40]
    ws.append(names)
    for i, r in enumerate(rows.itertuples(), 1):
        ws.append([r.order, r.job_id, r.title, r.company, clean(r.description), "", ""])
        for col in (3, 4, 5):                       # a leading '=' must stay text
            ws.cell(i + 1, col).data_type = "s"
        ws.row_dimensions[i + 1].height = 220
    for c, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(1, c).column_letter].width = w
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"F2:F{ws.max_row}")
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
    wl.column_dimensions["A"].width, wl.column_dimensions["B"].width = 16, 120
    for a, b in wl.iter_rows():
        a.font, b.font = Font(name="Arial", size=10, bold=True), FONT
        a.alignment = b.alignment = Alignment(vertical="top", wrap_text=True)
    wb.save(out)


def write_annotator_file(rows, name):
    legend = "\n".join(f"- **{k}**: {v}" for k, v in LEGEND if k not in ("How to label", "Not sure"))
    parts = [f"# Management labels, annotator {name}: {len(rows)} job postings\n",
             "For each posting, decide whether the job is a management role, by this Legend:\n", legend, "",
             f"Write one line per posting to labels_{name}.csv with the header `job_id,is_manager,evidence`: "
             "is_manager is yes, no or unclear; evidence is a short quote from the posting (under 120 "
             "characters, in double quotes) that decided it.\n"]
    for r in rows.itertuples():
        parts.append(f"---\n## #{r.order} | job_id {r.job_id}\nTitle: {r.title}\nCompany: {r.company or '-'}\n"
                     f"Description:\n{clean(r.description)}\n")
    (ANNOT_DIR / f"annotator_{name}.md").write_text("\n".join(parts), encoding="utf-8")


def create():
    for path in (KEY_CSV, BLIND_XLSX, ANNOT_DIR):
        if path.exists():
            raise SystemExit(f"{path} already exists: not overwritten, it may hold labels.")
    with db.connect() as conn:
        df = pd.DataFrame(conn.execute(SQL).fetchall(),
                          columns=["job_pk", "job_id", "title", "company", "description", "rule", "llm"])
    total = len(df)
    dis = df[df["rule"] != df["llm"]].copy()
    dis = dis.sample(frac=1, random_state=SEED).reset_index(drop=True)
    dis["order"] = np.arange(1, len(dis) + 1)
    dis["annotator"] = ["AB" if i < N_OVERLAP else "AB"[(i - N_OVERLAP) % 2] for i in range(len(dis))]
    dis["seen_before"] = dis["job_id"].isin(seen_before())
    dis["rule"] = np.where(dis["rule"], "yes", "no")
    dis["llm"] = np.where(dis["llm"], "yes", "no")

    dis[["order", "job_id", "job_pk", "rule", "llm", "seen_before", "annotator"]].to_csv(KEY_CSV, index=False)
    META_JSON.write_text(json.dumps({
        "created": str(date.today()), "seed": SEED, "llm_model": config.OLLAMA_MODEL,
        "postings_compared": total, "disagreements": len(dis),
        "rule_only": int((dis["rule"] == "yes").sum()), "llm_only": int((dis["llm"] == "yes").sum()),
        "seen_before": int(dis["seen_before"].sum()), "overlap": N_OVERLAP}, indent=2), encoding="utf-8")
    write_blind_sheet(dis.head(N_OVERLAP), BLIND_XLSX)
    ANNOT_DIR.mkdir()
    for name in "AB":
        write_annotator_file(dis[dis["annotator"].str.contains(name)], name)
    print(f"{len(dis)} disagreements of {total} postings: rule only {(dis['rule'] == 'yes').sum()}, "
          f"LLM only {(dis['llm'] == 'yes').sum()}, seen before {int(dis['seen_before'].sum())}")
    print(f"Saved {KEY_CSV.name}, {BLIND_XLSX.name} ({N_OVERLAP} postings) and {ANNOT_DIR.name}/annotator_A.md "
          f"({dis['annotator'].str.contains('A').sum()}), annotator_B.md ({dis['annotator'].str.contains('B').sum()})")


def annotator_labels():
    frames = []
    for name in "AB":
        path = ANNOT_DIR / f"labels_{name}.csv"
        if not path.exists():
            raise SystemExit(f"{path} is missing.")
        d = pd.read_csv(path, dtype=str).fillna("")
        d["is_manager"] = d["is_manager"].str.strip().str.lower()
        bad = d[~d["is_manager"].isin(LABELS)]
        if len(bad):
            raise SystemExit(f"{path.name}: {len(bad)} rows with a label other than {LABELS}: {bad['job_id'].tolist()[:10]}")
        frames.append(d.assign(annotator=name))
    return pd.concat(frames, ignore_index=True)


def author_labels(reviewed=True):
    """The author's blind labels; with reviewed=True, the label chosen in management_review.xlsx replaces
    the blind one where the review sheet has it."""
    if not BLIND_XLSX.exists():
        return pd.DataFrame(columns=["job_id", "title", "is_manager", "review_note"])
    d = pd.read_excel(BLIND_XLSX, sheet_name="Labels", dtype=str).fillna("")
    d["is_manager"] = d["is_manager"].str.strip().str.lower()
    if reviewed and REVIEW_XLSX.exists():
        r = pd.read_excel(REVIEW_XLSX, sheet_name="Review", dtype=str).fillna("")
        r["reviewed_label"] = r["reviewed_label"].str.strip().str.lower()
        new = r[r["reviewed_label"].isin(LABELS)].set_index("job_id")["reviewed_label"]
        d["is_manager"] = d["job_id"].map(new).fillna(d["is_manager"])
    return d[d["is_manager"].isin(LABELS)][["job_id", "title", "is_manager", "review_note"]]


def review():
    """A sheet of the postings where the author's blind label differs from either annotator: full text, the
    three labels and the annotators' evidence, never the rule's or the LLM's answer. reviewed_label starts as
    the author's label; keep it or change it, and say why in reason."""
    if REVIEW_XLSX.exists():
        raise SystemExit(f"{REVIEW_XLSX} already exists: not overwritten, it may hold your review.")
    blind = pd.read_excel(BLIND_XLSX, sheet_name="Labels", dtype=str).fillna("").rename(columns={"#": "order"})
    blind["is_manager"] = blind["is_manager"].str.strip().str.lower()
    ann = annotator_labels()
    a = ann[ann["annotator"] == "A"].set_index("job_id")
    b = ann[ann["annotator"] == "B"].set_index("job_id")
    rows = blind[(blind["is_manager"] != blind["job_id"].map(a["is_manager"]))
                 | (blind["is_manager"] != blind["job_id"].map(b["is_manager"]))]
    wb = Workbook()
    ws = wb.active
    ws.title = "Review"
    names = ["#", "job_id", "title", "company", "description", "your_label", "annotator_A", "evidence_A",
             "annotator_B", "evidence_B", "reviewed_label", "reason"]
    widths = [5, 11, 36, 20, 100, 11, 11, 34, 11, 34, 14, 40]
    ws.append(names)
    for i, r in enumerate(rows.itertuples(), 1):
        ws.append([r.order, r.job_id, r.title, r.company, clean(r.description), r.is_manager,
                   a.at[r.job_id, "is_manager"], a.at[r.job_id, "evidence"],
                   b.at[r.job_id, "is_manager"], b.at[r.job_id, "evidence"], r.is_manager, ""])
        for col in (3, 4, 5, 8, 10):
            ws.cell(i + 1, col).data_type = "s"
        ws.row_dimensions[i + 1].height = 220
    for c, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(1, c).column_letter].width = w
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=False)
    ws.add_data_validation(dv)
    dv.add(f"K2:K{ws.max_row}")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font, cell.border = FONT, BORDER
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    for cell in ws[1]:
        cell.font, cell.fill = BOLD, FILL
        cell.alignment = Alignment(vertical="center", horizontal="center")
    ws.freeze_panes = "C2"
    wl = wb.create_sheet("Legend")
    wl.append(("How to review", "Each row is a posting where your blind label differs from at least one "
                                "annotator. Read the text and the annotators' quotes, then keep your label or change "
                                "reviewed_label, and write why in reason. Changing it is not required: keep it "
                                "whenever you still think it is right."))
    for row in LEGEND[1:]:
        wl.append(row)
    wl.column_dimensions["A"].width, wl.column_dimensions["B"].width = 16, 120
    for x, y in wl.iter_rows():
        x.font, y.font = Font(name="Arial", size=10, bold=True), FONT
        x.alignment = y.alignment = Alignment(vertical="top", wrap_text=True)
    wb.save(REVIEW_XLSX)
    print(f"Saved {len(rows)} postings to review in {REVIEW_XLSX}")


def agree(a, b, label_a, label_b):
    from sklearn.metrics import cohen_kappa_score
    m = a.merge(b, on="job_id", suffixes=("_1", "_2"))
    if m.empty:
        print(f"{label_a} / {label_b}: no posting labeled by both yet")
        return
    same = m["is_manager_1"] == m["is_manager_2"]
    print(f"{label_a} / {label_b}: {len(m)} postings | agreement {same.mean():.3f} | "
          f"Cohen's kappa {cohen_kappa_score(m['is_manager_1'], m['is_manager_2']):.3f}")
    print(pd.crosstab(m["is_manager_1"], m["is_manager_2"], rownames=[label_a], colnames=[label_b]).to_string())
    for r in m[~same].itertuples():
        print(f"  {r.job_id} | {label_a} {r.is_manager_1} | {label_b} {r.is_manager_2}")
    print()


def agreement():
    ann = annotator_labels()
    a = ann[ann["annotator"] == "A"][["job_id", "is_manager"]]
    b = ann[ann["annotator"] == "B"][["job_id", "is_manager"]]
    agree(a, b, "annotator A", "annotator B")
    versions = [("author (blind)", author_labels(reviewed=False))]
    if REVIEW_XLSX.exists():
        versions.append(("author (reviewed)", author_labels(reviewed=True)))
    for name, auth in versions:
        auth = auth[["job_id", "is_manager"]]
        agree(auth, a, name, "annotator A")
        agree(auth, b, name, "annotator B")


def merge():
    """Final label of each posting: a decision recorded in management_settled.csv, else the author's label,
    else the annotators' label (both must agree where both labeled)."""
    if FINAL_CSV.exists():
        raise SystemExit(f"{FINAL_CSV} already exists: not overwritten.")
    key = pd.read_csv(KEY_CSV, dtype=str)
    ann = annotator_labels()
    settled = (pd.read_csv(SETTLED_CSV, dtype=str).fillna("") if SETTLED_CSV.exists()
               else pd.DataFrame(columns=["job_id", "is_manager", "reason"]))
    auth = author_labels().set_index("job_id")["is_manager"]
    rows, open_cases = [], []
    for job_id in key["job_id"]:
        s = settled[settled["job_id"] == job_id]
        given = ann[ann["job_id"] == job_id]["is_manager"].unique()
        if len(s):
            rows.append((job_id, s["is_manager"].iloc[0], "settled: " + s["reason"].iloc[0]))
        elif job_id in auth.index:
            rows.append((job_id, auth[job_id], "author"))
        elif len(given) == 1:
            rows.append((job_id, given[0], "annotator"))
        else:
            open_cases.append((job_id, list(given)))
    if open_cases:
        raise SystemExit(f"{len(open_cases)} postings have no final label (missing, or annotators disagree and "
                         f"no author or settled label): {open_cases[:10]}")
    pd.DataFrame(rows, columns=["job_id", "is_manager", "source"]).to_csv(FINAL_CSV, index=False)
    print(f"Saved {len(rows)} final labels to {FINAL_CSV.name}")


def outcome(d):
    """Counts on the disagreements: which method is right, managers found by one method only, false alarms."""
    from scipy.stats import binomtest
    rule_only, llm_only = d[d["rule"] == "yes"], d[d["llm"] == "yes"]
    res = {
        "postings": len(d),
        "managers_found_by_rule_only": int((rule_only["label"] == "yes").sum()),
        "false_alarms_of_rule_only": int((rule_only["label"] == "no").sum()),
        "managers_found_by_llm_only": int((llm_only["label"] == "yes").sum()),
        "false_alarms_of_llm_only": int((llm_only["label"] == "no").sum()),
    }
    res["rule_right"] = res["managers_found_by_rule_only"] + res["false_alarms_of_llm_only"]
    res["llm_right"] = res["managers_found_by_llm_only"] + res["false_alarms_of_rule_only"]
    n = res["rule_right"] + res["llm_right"]
    res["mcnemar_exact_p"] = float(binomtest(res["rule_right"], n, 0.5).pvalue) if n else float("nan")
    return res


def score():
    key = pd.read_csv(KEY_CSV, dtype=str)
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    labels = pd.read_csv(FINAL_CSV, dtype=str)
    d = key.merge(labels, on="job_id")
    print(f"{len(d)} of {len(key)} disagreements labeled | labels: {d['is_manager'].value_counts().to_dict()}")
    print(f"Compared over {meta['postings_compared']} postings (rule and LLM agree on the others)\n")
    results = {"meta": meta, "label_counts": d["is_manager"].value_counts().to_dict(), "scenarios": {}}
    for scenario in ("unclear left out", "unclear counted as yes", "unclear counted as no"):
        dd = d.copy()
        if scenario == "unclear left out":
            dd = dd[dd["is_manager"] != "unclear"]
        dd["label"] = dd["is_manager"].replace({"unclear": "yes" if "yes" in scenario else "no"})
        parts = {"all": dd, "never seen before": dd[dd["seen_before"] != "True"]}
        results["scenarios"][scenario] = {}
        print(f"=== {scenario} ===")
        for part, g in parts.items():
            r = outcome(g)
            r["accuracy_gain_of_llm_over_whole_db"] = (r["llm_right"] - r["rule_right"]) / meta["postings_compared"]
            results["scenarios"][scenario][part] = r
            print(f"  {part:18} {r['postings']:4} postings | rule right {r['rule_right']:4} | LLM right "
                  f"{r['llm_right']:4} | exact McNemar p = {r['mcnemar_exact_p']:.2g} | accuracy difference over "
                  f"the database (LLM - rule) {100 * r['accuracy_gain_of_llm_over_whole_db']:+.2f} points")
            print(f"  {'':18} managers found by one method only: rule {r['managers_found_by_rule_only']}, LLM "
                  f"{r['managers_found_by_llm_only']} | false alarms of one method only: rule "
                  f"{r['false_alarms_of_rule_only']}, LLM {r['false_alarms_of_llm_only']}")
        print()
    RESULT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {RESULT_JSON}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    steps = {"create": create, "agreement": agreement, "review": review, "merge": merge, "score": score}
    for name in steps:
        g.add_argument(f"--{name}", action="store_true")
    args = ap.parse_args()
    steps[next(k for k in steps if getattr(args, k))]()


if __name__ == "__main__":
    main()
