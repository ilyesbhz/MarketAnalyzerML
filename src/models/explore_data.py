"""Exploration checks before modelling (course chapter 2.1): class balance, rank correlations, outliers.

    python -m src.models.explore_data

1. Class balance of the four salary brackets, and what a model that always answers the largest
   bracket would score: on unbalanced classes, accuracy alone is misleading.
2. Spearman rank correlations between the bracket and the ordered fields (experience asked, education
   asked, description length). Spearman and not Pearson: the bracket is an ordered class, not a
   number, and a link need not be a straight line. Each is also computed inside the SIVP and non-SIVP
   postings, since a correlation over the whole file can hide, or reverse, the one inside each group.
3. Outliers of the Adzuna yearly salaries (the postings of salary_regression, before its bounds): the
   interquartile-range rule, per country, since each country has its own currency and pay level. Pay is
   skewed, so on the raw scale the rule flags only high salaries; it is applied to the log salary,
   which flags both tails. Flagged postings are counted and described: they are diagnosed, not
   deleted. salary_regression removes only values that cannot be a yearly salary (below 8,000 or above
   400,000 in the local currency).

Writes data/models/data_exploration.json and data/models/figures/adzuna_salary_outliers.png.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

import config  # noqa: E402
from src.database import db  # noqa: E402
from src.models.salary_regression import COUNTRIES, SQL  # noqa: E402
from src.models.train_salary import BRACKETS, bracket_of, load_jobs  # noqa: E402

OUT_JSON = config.MODEL_DIR / "data_exploration.json"
FIGURE = config.MODEL_DIR / "figures" / "adzuna_salary_outliers.png"
ORDERED = {"experience asked (years)": "experience_min_years",
           "education asked (Bac+N)": "education_level",
           "description length (log)": "log_desc_len"}
BOUNDS = (8000, 400000)                       # the plausibility bounds of salary_regression


def class_balance(y):
    counts = pd.Series(y).value_counts().sort_index()
    return {"postings": int(len(y)),
            "brackets": {BRACKETS[k]: {"postings": int(c), "share": float(c / len(y))} for k, c in counts.items()},
            "largest_to_smallest": float(counts.max() / counts.min()),
            "majority_class_accuracy": float(counts.max() / len(y))}


def correlations(labeled, y):
    sivp = labeled["employment_types"].str.contains("SIVP").to_numpy()
    out = {}
    for name, col in ORDERED.items():
        x = labeled[col].to_numpy(dtype=float)
        ok = ~np.isnan(x)
        row = {"postings": int(ok.sum()),
               "spearman": float(spearmanr(x[ok], y[ok]).statistic),
               "pearson": float(pearsonr(x[ok], y[ok]).statistic)}
        for group, mask in (("SIVP postings", sivp), ("other postings", ~sivp)):
            m = ok & mask
            row[group] = {"postings": int(m.sum()), "spearman": float(spearmanr(x[m], y[m]).statistic)}
        out[name] = row
    return out


def load_adzuna():
    with db.connect() as conn:
        cur = conn.execute(SQL)
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def outliers(data):
    out = {}
    for code, label in COUNTRIES.items():
        d = data[data["country"] == code]
        s = d["salary"].to_numpy()
        part_time = d["contract"].str.contains("part_time").to_numpy()
        q1, q3 = np.percentile(s, [25, 75])
        raw_high = q3 + 1.5 * (q3 - q1)
        l1, l3 = np.percentile(np.log(s), [25, 75])
        low, high = np.exp(l1 - 1.5 * (l3 - l1)), np.exp(l3 + 1.5 * (l3 - l1))
        is_low, is_high = s < low, s > high
        out[code] = {
            "country": label, "postings": int(len(s)), "median": float(np.median(s)),
            "q1": float(q1), "q3": float(q3),
            "raw_scale": {"upper_fence": float(raw_high), "flagged_high": int((s > raw_high).sum()),
                          "flagged_low": int((s < q1 - 1.5 * (q3 - q1)).sum())},
            "log_scale": {"lower_fence": float(low), "upper_fence": float(high),
                          "flagged_low": int(is_low.sum()), "flagged_high": int(is_high.sum()),
                          "part_time_share_flagged_low": float(part_time[is_low].mean()) if is_low.any() else None,
                          "part_time_share_all": float(part_time.mean()),
                          "lowest": d[is_low].nsmallest(3, "salary")[["salary", "title"]].to_dict("records"),
                          "highest": d[is_high].nlargest(3, "salary")[["salary", "title"]].to_dict("records")},
            "removed_by_bounds": {"below": int((s < BOUNDS[0]).sum()), "above": int((s > BOUNDS[1]).sum())},
        }
    return out


def plot_outliers(data, result):
    """Box plots of the salary relative to each country's median, on a log scale: the whiskers stop at
    the interquartile-range fences of the log salary, and the dots beyond them are the flagged postings."""
    codes = list(COUNTRIES)[::-1]                      # France on top
    values = [np.log2(data.loc[data["country"] == c, "salary"].to_numpy() / result[c]["median"]) for c in codes]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.boxplot(values, orientation="horizontal", whis=1.5, widths=0.5, patch_artist=True,
               boxprops={"facecolor": "#dfe3ea", "edgecolor": "#4a5160", "linewidth": 1},
               whiskerprops={"color": "#4a5160", "linewidth": 1}, capprops={"color": "#4a5160", "linewidth": 1},
               medianprops={"color": "#1f2430", "linewidth": 2},
               flierprops={"marker": "o", "markersize": 3, "markerfacecolor": "#e70013", "markeredgecolor": "none",
                           "alpha": 0.35})
    ax.set_yticks(range(1, len(codes) + 1),
                  [f"{COUNTRIES[c]}\n{result[c]['postings']:,} postings" for c in codes])
    ticks = np.arange(-4, 5)
    ax.set_xticks(ticks, [f"×{2.0 ** t:g}" if t >= 0 else f"×1/{2 ** -t:g}" for t in ticks])
    ax.set_xlim(-4.6, 4.6)
    for i, c in enumerate(codes, start=1):
        r = result[c]["log_scale"]
        ax.text(4.5, i + 0.3, f"flagged: {r['flagged_low']} low, {r['flagged_high']} high", ha="right",
                va="center", fontsize=8, color="#1f2430")
    ax.set_xlabel("Yearly salary relative to the country's median (log scale)")
    ax.set_title("Interquartile-range rule on the log salary, per country (dots: flagged postings)", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)


def main():
    jobs = load_jobs()
    labeled = jobs[jobs["salary_kind"] == "bracket"].reset_index(drop=True)
    y = labeled["salary_min"].map(bracket_of).to_numpy()

    balance = class_balance(y)
    print(f"Salary brackets ({balance['postings']} postings):",
          {k: f"{v['postings']} ({v['share']:.1%})" for k, v in balance["brackets"].items()},
          f"| largest / smallest {balance['largest_to_smallest']:.1f} | always answering the largest bracket: "
          f"accuracy {balance['majority_class_accuracy']:.3f}")

    corr = correlations(labeled, y)
    print("\nRank correlation with the bracket (Spearman; Pearson for comparison):")
    for name, r in corr.items():
        print(f"  {name:<28} n={r['postings']:<5} Spearman {r['spearman']:+.3f} | Pearson {r['pearson']:+.3f} | "
              f"SIVP {r['SIVP postings']['spearman']:+.3f} (n={r['SIVP postings']['postings']}) | "
              f"other {r['other postings']['spearman']:+.3f} (n={r['other postings']['postings']})")

    data = load_adzuna()
    out = outliers(data)
    print("\nAdzuna yearly salaries, interquartile-range rule per country:")
    for code, r in out.items():
        lg, rw = r["log_scale"], r["raw_scale"]
        print(f"  {r['country']:<22} n={r['postings']:<6} median {r['median']:>8,.0f} | raw scale: "
              f"{rw['flagged_high']} flagged high, {rw['flagged_low']} low | log scale: fences "
              f"[{lg['lower_fence']:,.0f}, {lg['upper_fence']:,.0f}], flagged {lg['flagged_low']} low "
              f"(part time {lg['part_time_share_flagged_low'] or 0:.0%} vs {lg['part_time_share_all']:.0%} overall), "
              f"{lg['flagged_high']} high | bounds remove {r['removed_by_bounds']}")
    plot_outliers(data, out)

    OUT_JSON.write_text(json.dumps({"salary_class_balance": balance, "rank_correlations": corr,
                                    "adzuna_outliers": out}, indent=1, ensure_ascii=False, default=float),
                        encoding="utf-8")
    print(f"\nSaved: {OUT_JSON} and {FIGURE}")


if __name__ == "__main__":
    main()
