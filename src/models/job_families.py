"""Job families: k-means clustering of the Tunisian postings by the skills and tools they ask for.

    python -m src.models.job_families

Unsupervised learning: no label is given, the groups are to be found (partitioning). Each posting is
described only by the skills the language model found in it and the tools the dictionary found. Its
title, sector and salary are not used, so they can check and describe the groups afterwards.

1. Representation: the posting's skill and tool list, written as one sentence and encoded by the
   multilingual sentence encoder already used for seniority (intfloat/multilingual-e5-base), length 1.
   A bag of skill phrases (TF-IDF, then a 100-dimension SVD) is kept as the baseline: postings share
   few exact phrases (about 7 each, among ~1,900 frequent ones), and k-means puts about half of them
   in one group.
2. k-means for k in K_VALUES, 5 random starts each: within-group inertia, mean silhouette (cosine)
   and stability, the mean adjusted Rand index between the 5 partitions. Rule fixed before looking at
   the groups: among the k whose partitions are stable (ARI >= MIN_STABILITY), the best silhouette.
3. Each family described by what sets it apart: its over-represented skills (share in the family
   divided by the share overall) and title words, its main sectors, the experience asked, the SIVP
   first-job contract, and, for the postings that state one, the salary bracket.
4. Agreement with the 23 sectors, not used to build the groups: normalised mutual information and
   adjusted Rand index (0 = no more than chance, 1 = the same partition).

Writes data/models/job_families.json, data/models/job_families.csv (the family of each posting) and
data/models/figures/job_families_k.png. The embeddings are cached in
data/models/embeddings_skills_e5_base.npz (not in git).
"""
import itertools
import json
import re
import unicodedata
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import TruncatedSVD  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score  # noqa: E402
from sklearn.preprocessing import normalize  # noqa: E402

import config  # noqa: E402
from src.database import db  # noqa: E402
from src.models.train_salary import BRACKETS, bracket_of  # noqa: E402

OUT = config.MODEL_DIR / "job_families.json"
OUT_CSV = config.MODEL_DIR / "job_families.csv"
FIG = config.MODEL_DIR / "figures" / "job_families_k.png"
CACHE = config.MODEL_DIR / "embeddings_skills_e5_base.npz"
ENCODER = "intfloat/multilingual-e5-base"
K_VALUES = [6, 8, 10, 12, 15, 20]
SEEDS = range(5)
MIN_STABILITY = 0.90
MAX_SKILLS = 15                      # the first skills listed by the model, plus every tool
SMALL_WORDS = {"de", "des", "du", "la", "le", "les", "d", "l", "et", "en", "a", "au", "aux", "un", "une", "the",
               "of", "and", "pour", "sur"}
TITLE_STOP = SMALL_WORDS | {"h", "f", "hf", "fh", "m", "chez", "with", "tunis", "sousse", "sfax", "ariana", "nabeul",
                            "monastir", "ben", "arous", "lac", "poste", "urgent", "recrute", "recrutement"}

SQL = """
SELECT f.job_pk, f.title, f.primary_sector_id, s.name AS sector, f.experience_min_years, f.employment_types,
       f.salary_kind, f.salary_min, e.tools, e.skills
FROM core.job_extraction e
JOIN core.fact_job f USING (job_pk)
LEFT JOIN core.dim_sector s ON s.sector_id = f.primary_sector_id
WHERE f.country = 'tn' AND NOT COALESCE(f.is_duplicate, FALSE)
ORDER BY f.job_pk
"""


def fold(text):
    return unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()


def skill_key(skill):
    """'Gestion des stocks' and 'gestion stock' -> 'gestion stock' (accents, small words, plural s/x removed)."""
    words = [w for w in re.split(r"[^a-z0-9+#]+", fold(skill)) if w and w not in SMALL_WORDS]
    return " ".join(w[:-1] if len(w) > 3 and w[-1] in "sx" else w for w in words)


def load():
    with db.connect() as conn:
        cur = conn.execute(SQL)
        df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    df["tools"] = df["tools"].map(lambda t: list(t or []))
    df["skills"] = df["skills"].map(lambda s: list(s or []))
    df = df[(df["skills"].map(len) + df["tools"].map(len)) > 0].reset_index(drop=True)
    df["items"] = [sorted({skill_key(s) for s in sk} - {""} | {"tool: " + t.lower() for t in tl})
                   for sk, tl in zip(df["skills"], df["tools"])]
    df["text"] = [", ".join(sk[:MAX_SKILLS] + tl) for sk, tl in zip(df["skills"], df["tools"])]
    return df


def embed(df):
    """One vector per posting, reusing the cached vectors of unchanged skill lists."""
    cached = {}
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        cached = {(int(k), str(t)): v for k, t, v in zip(z["job_pk"], z["text"], z["E"])}
    keys = list(zip(df["job_pk"].astype(int), df["text"]))
    todo = [i for i, key in enumerate(keys) if key not in cached]
    if todo:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(ENCODER)
        vecs = model.encode(["query: " + df["text"].iloc[i] for i in todo], batch_size=64,
                            normalize_embeddings=True, show_progress_bar=False)
        for i, v in zip(todo, vecs):
            cached[keys[i]] = v
        print(f"encoded {len(todo)} skill lists")
    E = np.vstack([cached[key] for key in keys]).astype(np.float32)
    np.savez_compressed(CACHE, job_pk=np.array([k for k, _ in keys]), text=np.array([t for _, t in keys]), E=E)
    return E


def bag_of_skills(df):
    """The baseline representation: TF-IDF of the normalised skill phrases, reduced by SVD."""
    tfidf = TfidfVectorizer(analyzer=lambda items: items, min_df=5, sublinear_tf=True).fit_transform(df["items"])
    keep = np.asarray(tfidf.sum(axis=1)).ravel() > 0
    return normalize(TruncatedSVD(100, random_state=0).fit_transform(tfidf[keep])), keep


def scan_k(E):
    rows = []
    for k in K_VALUES:
        labels, sil, inertia = [], [], []
        for seed in SEEDS:
            km = KMeans(k, n_init=10, random_state=seed).fit(E)
            labels.append(km.labels_)
            inertia.append(float(km.inertia_))
            sil.append(float(silhouette_score(E, km.labels_, metric="cosine", sample_size=5000, random_state=seed)))
        ari = [adjusted_rand_score(a, b) for a, b in itertools.combinations(labels, 2)]
        rows.append({"k": k, "silhouette_mean": float(np.mean(sil)), "silhouette_std": float(np.std(sil)),
                     "stability_ari_mean": float(np.mean(ari)), "stability_ari_min": float(np.min(ari)),
                     "inertia_mean": float(np.mean(inertia))})
        print(f"  k={k:>2}: silhouette {np.mean(sil):.3f} +/- {np.std(sil):.3f} | stability ARI {np.mean(ari):.2f} "
              f"(min {np.min(ari):.2f}) | inertia {np.mean(inertia):.0f}")
    stable = [r for r in rows if r["stability_ari_mean"] >= MIN_STABILITY]
    return rows, max(stable or rows, key=lambda r: r["silhouette_mean"])["k"]


def describe(df, labels):
    overall_items = Counter(i for it in df["items"] for i in it)
    words = [set(w for w in re.split(r"[^a-z0-9+#]+", fold(t)) if len(w) > 2 and w not in TITLE_STOP)
             for t in df["title"]]
    overall_words = Counter(w for ws in words for w in ws)
    n = len(df)
    stated = df["salary_kind"] == "bracket"
    bracket = df["salary_min"].map(lambda v: bracket_of(v) if pd.notna(v) else np.nan)
    sivp = df["employment_types"].fillna("").map(lambda s: "SIVP" in str(s))
    families = []
    for g in range(labels.max() + 1):
        m = labels == g
        size = int(m.sum())
        items = Counter(i for it in df.loc[m, "items"] for i in it)
        lift = {i: (c / size) / (overall_items[i] / n) for i, c in items.items() if c >= max(15, 0.04 * size)}
        tw = Counter(w for ws, keep in zip(words, m) if keep for w in ws)
        wlift = {w: (c / size) / (overall_words[w] / n) for w, c in tw.items() if c >= max(10, 0.04 * size)}
        b = bracket[m & stated].astype(int)
        families.append({
            "family": g, "postings": size, "share": size / n,
            "frequent_skills": [i for i, _ in items.most_common(8)],
            "distinctive_skills": sorted(lift, key=lambda i: -lift[i] * np.log1p(items[i]))[:8],
            "distinctive_title_words": sorted(wlift, key=lambda w: -wlift[w] * np.log1p(tw[w]))[:8],
            "sectors": {s: float(v) for s, v in df.loc[m, "sector"].fillna("unknown").value_counts(normalize=True)
                        .head(3).items()},
            "mean_experience_asked": float(pd.to_numeric(df.loc[m, "experience_min_years"], errors="coerce").mean()),
            "sivp_share": float(sivp[m].mean()),
            "stating_salary": int((m & stated).sum()), "stating_share": float(stated[m].mean()),
            "brackets": {BRACKETS[k]: float((b == k).mean()) for k in range(len(BRACKETS))} if len(b) else {},
            "share_1500_or_more": float((b >= 2).mean()) if len(b) else None,
        })
    return families


def plot(rows, chosen):
    k = [r["k"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    panels = ((axes[0], [r["silhouette_mean"] for r in rows], [r["silhouette_std"] for r in rows],
               "Mean silhouette (cosine)"),
              (axes[1], [r["stability_ari_mean"] for r in rows], None, "Stability (ARI between 5 starts)"))
    for ax, y, err, title in panels:
        ax.errorbar(k, y, yerr=err, color="#3b4a63", marker="o", markersize=4, linewidth=1.5, capsize=3)
        ax.axvline(chosen, color="#e70013", linestyle=":", linewidth=1.2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("number of families k")
        ax.set_xticks(k)
        ax.grid(axis="y", color="#e5e5e5")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[1].axhline(MIN_STABILITY, color="#999999", linestyle="--", linewidth=1)
    axes[1].text(k[-1], MIN_STABILITY + 0.01, f"threshold {MIN_STABILITY}", ha="right", va="bottom", fontsize=8,
                 color="#555555")
    axes[0].text(chosen + 0.3, axes[0].get_ylim()[0], f"k = {chosen}", fontsize=8, color="#555555", va="bottom")
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)
    plt.close(fig)


def main():
    df = load()
    print(f"{len(df)} Tunisian postings with skills or tools")
    E = embed(df)
    print("k-means on the sentence embeddings:")
    rows, k = scan_k(E)
    final = KMeans(k, n_init=10, random_state=0).fit(E)
    labels = final.labels_
    sector = df["primary_sector_id"].fillna(-1).to_numpy()
    agreement = {"nmi_with_sectors": float(normalized_mutual_info_score(sector, labels)),
                 "ari_with_sectors": float(adjusted_rand_score(sector, labels)),
                 "silhouette": float(silhouette_score(E, labels, metric="cosine")),
                 "largest_family_share": float(np.bincount(labels).max() / len(labels))}
    Z, keep = bag_of_skills(df)
    bag = KMeans(k, n_init=10, random_state=0).fit(Z)
    baseline = {"postings": int(keep.sum()),
                "nmi_with_sectors": float(normalized_mutual_info_score(sector[keep], bag.labels_)),
                "ari_with_sectors": float(adjusted_rand_score(sector[keep], bag.labels_)),
                "silhouette": float(silhouette_score(Z, bag.labels_, metric="cosine")),
                "largest_family_share": float(np.bincount(bag.labels_).max() / keep.sum())}
    print(f"chosen k = {k}: {agreement} | bag of skills, same k: {baseline}")
    families = describe(df, labels)
    for f in sorted(families, key=lambda f: -f["postings"]):
        print(f"\n#{f['family']} {f['postings']} postings ({f['share']:.1%}) | exp {f['mean_experience_asked']:.1f} y | "
              f"SIVP {f['sivp_share']:.0%} | stating {f['stating_share']:.0%} | >=1500: {f['share_1500_or_more']}")
        print("   skills :", ", ".join(f["distinctive_skills"]))
        print("   titles :", ", ".join(f["distinctive_title_words"]))
        print("   sectors:", ", ".join(f"{s} {v:.0%}" for s, v in f["sectors"].items()))
    plot(rows, k)
    pd.DataFrame({"job_pk": df["job_pk"], "family": labels}).to_csv(OUT_CSV, index=False)
    OUT.write_text(json.dumps({"postings": int(len(df)), "encoder": ENCODER, "k_scan": rows, "chosen_k": k,
                               "rule": f"among the k with mean stability ARI >= {MIN_STABILITY}, the best silhouette",
                               "agreement": agreement, "bag_of_skills_same_k": baseline, "families": families},
                              indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {OUT}, {OUT_CSV}, {FIG}")


if __name__ == "__main__":
    main()
