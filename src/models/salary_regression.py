"""Salary regression on Adzuna postings with an exact yearly salary (France, UK, Canada, Germany).

    python -m src.models.salary_regression

Tanitjobs only gives brackets (a classification task, see train_salary). Adzuna postings often state
one exact yearly amount, which makes a regression task: predict the yearly salary from the posting.

  - Data: Adzuna postings whose employer states the salary (not Adzuna's own estimate), stated per
    year, duplicates removed. One model per country, since the currencies differ.
  - Target: log of the yearly salary (pay is skewed; errors become proportional). Predictions are
    turned back into money for RMSE and MAE.
  - Features: TF-IDF of the title and the (500-character) description, sector, region, contract.
  - Models: median of the training fold (baseline), ridge regression on the sparse features, and a
    random forest and gradient boosting on a compact version of them (text reduced to 100 dimensions
    by truncated SVD, plus the one-hot fields).
  - Why ridge and not plain least squares: there are more feature columns than postings (n < c + 1),
    so X'X is singular and the normal equation has infinitely many solutions; the ridge penalty
    lambda * sum(a_j^2) makes X'X + lambda*I invertible and limits overfitting.
  - Choice of lambda (scikit-learn's alpha): inside each outer training fold, by an inner 3-fold
    cross-validation grouped by company (nested cross-validation), so the postings being evaluated
    never influence the choice. The training and validation R2 of every lambda are also kept, for a
    validation curve (underfitting on the right, overfitting on the left).
  - Evaluation: 5-fold cross-validation grouped by company, as for the bracket model. Metrics: RMSE
    and MAE in the local currency, R2 on the yearly salary and on its log, and the median absolute
    percentage error; each as the mean and standard deviation over the 5 folds (and pooled over all
    out-of-fold predictions).

Writes data/models/salary_regression_metrics.json and two figures in data/models/figures/.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.decomposition import TruncatedSVD  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

import config  # noqa: E402
from src.database import db  # noqa: E402

COUNTRIES = {"fr": "France (EUR)", "gb": "United Kingdom (GBP)", "ca": "Canada (CAD)", "de": "Germany (EUR)"}
LAMBDAS = [0.1, 0.3, 1, 3, 10, 30]          # ridge penalty (scikit-learn's alpha), chosen by inner CV
FOLDS, INNER_FOLDS = 5, 3
METRICS = ("rmse", "mae", "r2", "r2_log", "median_ape")
OUT_JSON = config.MODEL_DIR / "salary_regression_metrics.json"
FIG_DIR = config.MODEL_DIR / "figures"
SQL = """
SELECT f.job_pk, f.country, f.title, coalesce(f.description, '') AS description, coalesce(s.name, '') AS sector,
       coalesce(f.region, '') AS region, coalesce(array_to_string(f.employment_types, '|'), '') AS contract,
       coalesce(f.company_id::text, 'job' || f.job_pk) AS company, v.salary_annual::float AS salary
FROM core.fact_job f
JOIN core.v_job_salary v USING (job_pk)
LEFT JOIN core.dim_sector s ON s.sector_id = f.primary_sector_id
WHERE f.source_id = 2 AND f.salary_kind = 'exact' AND NOT f.is_duplicate
  AND v.salary_unit = 'year' AND v.salary_annual IS NOT NULL
ORDER BY f.job_pk
"""   # fixed row order: the random forest's bootstrap samples depend on it, so results are reproducible


def split_pipe(v):
    return [x for x in str(v).split("|") if x]


class Features:
    """Sparse text + one-hot features; dense=True also gives the SVD-reduced version for tree models."""

    def __init__(self, dense):
        self.dense = dense
        self.title = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        self.desc = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_features=30000)
        self.cats = {c: CountVectorizer(tokenizer=split_pipe, lowercase=False, token_pattern=None, binary=True)
                     for c in ("sector", "region", "contract")}
        self.svd = TruncatedSVD(n_components=100, random_state=0)

    def _parts(self, df, fit):
        f = "fit_transform" if fit else "transform"
        text = sparse.hstack([getattr(self.title, f)(df["title"]), getattr(self.desc, f)(df["description"])]).tocsr()
        cats = sparse.hstack([getattr(v, f)(df[c]) for c, v in self.cats.items()]).tocsr()
        return text, cats

    def fit_transform(self, df):
        text, cats = self._parts(df, True)
        if not self.dense:
            return sparse.hstack([text, cats]).tocsr()
        return np.hstack([self.svd.fit_transform(text), cats.toarray()])

    def transform(self, df):
        text, cats = self._parts(df, False)
        if not self.dense:
            return sparse.hstack([text, cats]).tocsr()
        return np.hstack([self.svd.transform(text), cats.toarray()])


class Model:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, df, y):
        if self.kind == "median":
            self.median = float(np.median(y))
            return self
        self.features = Features(dense=self.kind != "ridge")
        X = self.features.fit_transform(df)
        self.model = {"ridge": lambda: Ridge(alpha=1.0),
                      "random_forest": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                                                     n_jobs=-1, random_state=0),
                      "gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                                                                random_state=0)}[self.kind]()
        self.model.fit(X, y)
        return self

    def predict(self, df):
        if self.kind == "median":
            return np.full(len(df), self.median)
        return self.model.predict(self.features.transform(df))


KINDS = {"median (baseline)": "median", "ridge regression": "ridge", "random forest": "random_forest",
         "gradient boosting": "gradient_boosting"}
SIMPLEST_FIRST = ["ridge regression", "random forest", "gradient boosting"]
BEST_RULE = ("highest mean R2 (log) over the folds; a simpler model within one fold standard deviation of it "
             "is preferred (ridge, then random forest, then gradient boosting)")


def choose_best(result):
    """Decision rule: a gap smaller than one fold standard deviation is not a real difference, so the
    simplest model within that distance of the highest mean R2 (log) is kept."""
    score = {k: result[k]["folds"]["r2_log"] for k in SIMPLEST_FIRST}
    top = max(SIMPLEST_FIRST, key=lambda k: score[k]["mean"])
    return next(k for k in SIMPLEST_FIRST if score[top]["mean"] - score[k]["mean"] <= score[top]["std"])


def metrics(salary, pred_log):
    pred = np.exp(pred_log)
    return {"rmse": float(np.sqrt(mean_squared_error(salary, pred))), "mae": float(mean_absolute_error(salary, pred)),
            "r2": float(r2_score(salary, pred)), "r2_log": float(r2_score(np.log(salary), pred_log)),
            "median_ape": float(np.median(np.abs(pred - salary) / salary))}


def ridge_fold(df, y, groups, tr, va):
    """Ridge on one outer fold. Lambda is chosen by an inner GroupKFold on the training part only (nested
    cross-validation). Also returns the training and validation R2 (log) of every lambda, for the
    validation curve. -> (validation predictions with the chosen lambda, chosen lambda, train R2s, val R2s)"""
    sse = np.zeros(len(LAMBDAS))
    for itr, iva in GroupKFold(n_splits=INNER_FOLDS).split(tr, groups=groups[tr]):
        a, b = tr[itr], tr[iva]
        f = Features(dense=False)
        Xa, Xb = f.fit_transform(df.iloc[a]), f.transform(df.iloc[b])
        for j, lam in enumerate(LAMBDAS):
            sse[j] += float(((Ridge(alpha=lam).fit(Xa, y[a]).predict(Xb) - y[b]) ** 2).sum())
    best = int(np.argmin(sse))
    f = Features(dense=False)
    Xtr, Xva = f.fit_transform(df.iloc[tr]), f.transform(df.iloc[va])
    train_r2, val_r2, pred = [], [], None
    for j, lam in enumerate(LAMBDAS):
        model = Ridge(alpha=lam).fit(Xtr, y[tr])
        p = model.predict(Xva)
        train_r2.append(float(r2_score(y[tr], model.predict(Xtr))))
        val_r2.append(float(r2_score(y[va], p)))
        if j == best:
            pred = p
    return pred, LAMBDAS[best], train_r2, val_r2


def evaluate(df):
    y = np.log(df["salary"].to_numpy())
    salary = df["salary"].to_numpy()
    groups = df["company"].to_numpy()
    folds = list(GroupKFold(n_splits=FOLDS).split(df, y, groups))
    out, preds = {}, {}
    curve = {"lambdas": LAMBDAS, "train_r2_log": [], "val_r2_log": [], "chosen_lambda": []}
    for name, kind in KINDS.items():
        pred, per_fold = np.zeros(len(df)), []
        for tr, va in folds:
            if kind == "ridge":
                p, lam, train_r2, val_r2 = ridge_fold(df, y, groups, tr, va)
                curve["train_r2_log"].append(train_r2)
                curve["val_r2_log"].append(val_r2)
                curve["chosen_lambda"].append(lam)
            else:
                p = Model(kind).fit(df.iloc[tr], y[tr]).predict(df.iloc[va])
            pred[va] = p
            per_fold.append(metrics(salary[va], p))
        out[name] = {**metrics(salary, pred),                   # pooled over all out-of-fold predictions
                     "folds": {m: {"mean": float(np.mean([f[m] for f in per_fold])),
                                   "std": float(np.std([f[m] for f in per_fold])),
                                   "values": [f[m] for f in per_fold]} for m in METRICS}}
        preds[name] = pred
        f = out[name]["folds"]
        print(f"   {name:<20} RMSE {f['rmse']['mean']:>9,.0f} | MAE {f['mae']['mean']:>8,.0f} | "
              f"R2 {f['r2']['mean']:.3f} +/- {f['r2']['std']:.3f} | R2 (log) {f['r2_log']['mean']:.3f} "
              f"+/- {f['r2_log']['std']:.3f} | median abs. error {f['median_ape']['mean']:.1%}"
              + (f" | lambda per fold {curve['chosen_lambda']}" if kind == "ridge" else ""))
    return out, preds, curve


def main():
    with db.connect() as conn:
        cur = conn.execute(SQL)
        data = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    # keep plausible full-time yearly pay (drops a few data-entry errors)
    data = data[(data["salary"] >= 8000) & (data["salary"] <= 400000)].reset_index(drop=True)
    results, best_preds, curves = {}, {}, {}
    for code, label in COUNTRIES.items():
        df = data[data["country"] == code].reset_index(drop=True)
        n_features = Features(dense=False).fit_transform(df).shape[1]
        print(f"\n{label}: {len(df)} postings, {df['company'].nunique()} companies, {n_features} feature "
              f"columns (n < c + 1: {len(df) < n_features + 1}), median salary {df['salary'].median():,.0f}")
        results[code], preds, curves[code] = evaluate(df)
        results[code]["postings"] = len(df)
        results[code]["feature_columns"] = int(n_features)
        results[code]["ridge_validation_curve"] = curves[code]
        best = choose_best(results[code])
        results[code]["best"] = best
        best_preds[code] = (df["salary"].to_numpy(), np.exp(preds[best]), best)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_validation_curves(curves)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, code in zip(axes, ("fr", "gb", "ca")):
        true, pred, name = best_preds[code]
        ax.scatter(true / 1000, pred / 1000, s=4, alpha=0.25)
        lim = [min(true.min(), pred.min()) / 1000, np.percentile(true, 99) / 1000]
        ax.plot(lim, lim, color="black", linewidth=1)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        r = results[code][name]["folds"]
        ax.set_title(f"{COUNTRIES[code]}: {name}\nR2 (log) {r['r2_log']['mean']:.2f}, "
                     f"RMSE {r['rmse']['mean'] / 1000:.1f}k")
        ax.set_xlabel("Stated yearly salary (thousands)")
        ax.set_ylabel("Predicted (thousands)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "salary_regression_scatter.png", dpi=150)
    plt.close(fig)
    OUT_JSON.write_text(json.dumps({"cv": "5-fold GroupKFold by company; ridge lambda by inner 3-fold GroupKFold",
                                    "target": "log yearly salary", "lambdas": LAMBDAS, "best_rule": BEST_RULE,
                                    "results": results}, indent=1), encoding="utf-8")
    print(f"\nSaved: {OUT_JSON}, {FIG_DIR / 'salary_regression_scatter.png'} and "
          f"{FIG_DIR / 'salary_ridge_validation_curve.png'}")


def plot_validation_curves(curves):
    """Training and validation R2 (log) against lambda, mean and standard deviation over the outer folds."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, code in zip(axes, ("fr", "gb", "ca")):
        c = curves[code]
        lam = np.array(c["lambdas"])
        for key, style, color, label in (("train_r2_log", "--^", "#9aa3b2", "training postings"),
                                         ("val_r2_log", "-o", "#e70013", "validation postings")):
            v = np.array(c[key])
            ax.errorbar(lam, v.mean(axis=0), yerr=v.std(axis=0), fmt=style, color=color, capsize=3, label=label)
        chosen = max(set(c["chosen_lambda"]), key=c["chosen_lambda"].count)
        ax.axvline(chosen, color="black", linestyle=":", linewidth=1,
                   label="lambda chosen by the inner cross-validation (most often)")
        ax.set_xscale("log")
        ax.set_xlabel("lambda (left: weak penalty, right: strong)")
        ax.set_ylabel("R2 of the log salary")
        ax.set_title(f"{COUNTRIES[code]}, chosen lambda = {chosen:g}")
        ax.grid(alpha=0.3)
    # one legend under the panels, so it hides no error bar
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Ridge regression: validation curve over the penalty lambda (5 company-grouped folds)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG_DIR / "salary_ridge_validation_curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
