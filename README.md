# Tunisian Job Market Analyzer

Data engineering + machine learning project on the Tunisian job market (all sectors).
Source: public job postings on Tanitjobs (collected via the public sitemap, respecting robots.txt).

## Pipeline

```
Tanitjobs sitemap -> raw pages -> jobs_clean.csv --+
                                                   +-> PostgreSQL -> extraction (rules + local LLM)
Adzuna API -> raw results -------------------------+        |
                                                            +-> salary model -> quality checks
                                                            +-> JSON exports -> web app import
```

Run everything (this is what Windows Task Scheduler runs through `run_daily.bat`):

```
python -m src.pipeline.run_daily
python -m src.pipeline.run_daily --only tanitjobs      one branch: tanitjobs | adzuna | quality
```

First-time database setup: `python -m src.database.init_db`. To inspect the data:
`python -m src.database.summary` and `python -m src.database.show_views`.

All paths and settings live in `config.py` (set your contact email in `USER_AGENT` before scraping).

## Seniority, remote work and tools

These come from the rules in `src/extraction/rules.py` (the pipeline stores their result). The
command below scores them and compares them with the majority class and with a trained model
(TF-IDF + Logistic Regression for seniority, + Linear SVM for remote work):

```
python -m src.models.train_classifiers                     old 30-job test set
python -m src.models.train_classifiers --test-set fresh    fresh test set, once labeled
```

| Accuracy / macro F1 | Rules | Trained model | Majority class |
|---|---|---|---|
| Seniority, test (25 jobs) | 0.80 / 0.63 | 0.80 / 0.64 | 0.72 / 0.21 |
| Seniority, development (236 jobs) | 0.89 / 0.81 | 0.77 / 0.43 | 0.72 / 0.17 |
| Remote, test (30 jobs) | 0.90 / 0.65 | 0.77 / 0.29 | 0.87 / 0.31 |
| Remote, development (250 jobs) | 0.76 / 0.64 | 0.70 / 0.51 | 0.63 / 0.19 |

The development scores of the rules are optimistic (the rules were tuned on those labels), and the
development jobs were chosen to contain many level and work-mode words, so they do not represent
the usual postings. The old test set is too small to separate close methods. Jobs labeled `manager`
are left out of the seniority score: the rules report management separately (`is_managerial`).

Tools have no trained model: with ~120 distinct tools in ~260 labeled jobs, a one-vs-rest
classifier predicted nothing (F1 = 0). The dictionary scores F1 ≈ 0.81 on the labeled jobs, but
part of it was added after reading the errors on these same jobs, test set included; without those
additions the 30 test jobs score F1 ≈ 0.53.

Local LLMs (`llm_extract`, Ollama) were also scored on the fresh test set (150 random jobs,
reviewed labels), compared with `python -m src.evaluation.compare_llms`:

| | Rules | qwen2.5:7b | qwen3.5:4b | qwen3.5:9b |
|---|---|---|---|---|
| Seniority accuracy / macro F1 (LLM alone) | 0.88 / 0.70 | 0.67 / 0.54 | 0.71 / 0.60 | 0.70 / 0.54 |
| Management precision / recall | 0.86 / 0.92 | 0.89 / 0.96 | 0.93 / 1.00 | 0.92 / 0.89 |
| Tools precision / recall / F1 (LLM alone) | 0.76 / 0.91 / 0.83* | 0.67 / 0.80 / 0.73 | 0.81 / 0.75 / 0.78 | 0.71 / 0.91 / 0.80 |
| Seconds per job (RTX 4050, 6 GB) | | 3.4 | 2.0 | 6.9 (half on CPU) |

\* after adding dictionary names found on this set, so not held out; 0.79 before.

Every model is 10 to 25 points below the rules on seniority (95% interval): they guess the level
from the type of job. Using an LLM only where the rules find no level gives no gain. Adding
qwen2.5's tools to the rules raised recall (0.82 to 0.91) but lowered precision (0.77 to 0.65),
with company names, standards and topics. The stored seniority and tools therefore come from the
rules only. The LLM gives the skills, and qwen3.5:4b is used: best of the three and fastest.

**Fresh test set.** `data/gold/fresh_sample_labeled.xlsx` (made by
`python -m src.evaluation.make_fresh_sample`) holds 200 never-labeled jobs: 150 random ones for the
headline score and 50 containing a work-mode word, scored apart. It was labeled without looking at
predictions, then reviewed against the Legend (`make_fresh_review`, flags taken from the Legend, not
from the rules) into `fresh_reviewed_sample_labeled.xlsx`. Scores on the reviewed labels, with the
rules as they were before seeing this set:

| Fresh test set (reviewed labels) | Rules | Majority class |
|---|---|---|
| Seniority, 150 random jobs (accuracy / macro F1) | 0.88 / 0.70 | 0.79 / 0.18 |
| Remote, 150 random jobs (accuracy) | 0.98 | 0.98 |
| Remote, 50 work-mode jobs (accuracy) | 0.66 | 0.44 |
| Management title, 26 managers in 150 jobs | precision 0.86, recall 0.92 | |
| Tools (F1, micro) | 0.79 | |

Only 4 of the 150 random postings state a work mode, so the random part cannot measure remote
detection; the 50 work-mode jobs do. The remote rules were then fixed using errors seen on this set
("presentiel", "base sur site", a work mode in the title, "hybrid in-office/remote"): the work-mode
part rose to 0.92, but that figure is no longer a held-out score. The development jobs, not used for
this fix, rose from 0.72 to 0.76. A new fresh sample is needed for a clean remote score.

The tools dictionary was then extended with names the LLM found (5 of them in this set, ~50 more
from the whole database): the fresh-set tools F1 became 0.83, no longer held out; 0.79 stays the
fair score.

**Seniority after the test (5 December 2026).** A company's or a person's age is no longer read as
experience (20 years or more is ignored: "plus de 40 ans de savoir-faire"). It changed 40 of 8,155
postings, all from a false senior to unspecified; development score unchanged (0.886); fresh test
0.880 -> 0.873 (the one posting lost had no level in its text and was matched only through the
company's age). The Tanitjobs information-box experience field was tested as extra evidence on the
development postings and rejected: filled on 79% of postings, agrees with the text 68-81% of the
time, and lowers development accuracy to 0.37-0.64.

**Targeted seniority test set** (`python -m src.evaluation.make_level_sample --score`): 120 postings
whose text mentions a level or years, labeled with a stricter Legend (what is NOT evidence is listed).
Held-out score of the rules: 0.900 (junior recall 26/26, mid 15/17, senior 9/12). A second fix was
then made from its errors ("beginners welcome" phrasings no longer junior, more senior wordings,
"premiere experience" no longer cancels "minimum 3 ans"): 0.958 on this set (not held out), 65 of
8,155 postings changed, development unchanged (0.886), fresh test 0.873 -> 0.867 (the posting lost
says "debutant ou avec experience", unspecified by the Legend, labeled junior). Open choice:
"premiere experience" still counts as junior when no years are asked.

**500 held-out postings for seniority per level** (`make_level_sample --batch2`, then
`llm_extract --gold --set level2` and `make_level_sample --table level2`): postings that mention a
level or years, drawn after the last rule change. 400 were labeled by an LLM annotator (Claude) with
the Legend, blind to the methods' answers; 100 by the author, blind to the annotator
(`--agreement`: 89/100 identical, Cohen's kappa 0.846, all 11 disagreements due to two Legend rules
and settled by the Legend).

| Level (postings) | Rules recall [95% CI] / precision | qwen3.5:4b recall [95% CI] / precision |
|---|---|---|
| intern (28) | 0.93 [0.77-0.98] / 0.96 | 1.00 [0.88-1.00] / 0.97 |
| junior (85) | 0.94 [0.87-0.97] / 0.71 | 0.92 [0.84-0.96] / 0.94 |
| mid (70) | 0.94 [0.86-0.98] / 1.00 | 0.81 [0.71-0.89] / 0.74 |
| senior (83) | 0.94 [0.87-0.97] / 0.98 | 0.54 [0.44-0.65] / 0.54 |
| unspecified (234) | 0.86 [0.81-0.90] / 0.94 | 0.60 [0.54-0.66] / 0.92 |
| accuracy / macro F1 | 0.904 / 0.917 | 0.698 / 0.659 |

The rules' 32 false juniors: 17 more "beginners welcome" wordings, 7 "une premiere experience est un
atout", 4 "avec ou sans experience". Not fixed, so this set stays held out.

## Salary bracket model

Tanitjobs gives salaries only as brackets (TND / month), and about 20% of postings state
one. The model predicts the bracket of the others:

```
python -m src.models.train_salary              train, evaluate, save predictions to CSV
python -m src.models.train_salary --write-db   same, and store them in the database
```

- Classes: `<1000`, `1000-1500`, `1500-2000`, `>=2000` (the small top/bottom brackets are merged).
- Features: title and description (TF-IDF), experience years, education level, category,
  region, contract types, languages. Rule-based seniority and tools were tested and did
  not improve the score; rerun that comparison with `--compare-features`.
- Model: the average of a balanced logistic regression and an ordinal one; the prediction is the
  median bracket, the confidence its probability.
- Evaluation: 5-fold cross-validation grouped by company, then a time-based hold-out (train on
  older postings, test on the newest 20%), reported for all postings and for companies the model
  has never seen. The second is closer to real use: about 85% of the postings without a stated
  salary come from companies that never state one.

| Accuracy / macro F1 / within one bracket | New model | Previous (logistic regression) | Majority class |
|---|---|---|---|
| Cross-validation (1,458 jobs) | 0.62 / 0.51 / 0.94 | 0.62 / 0.50 / 0.92 | 0.48 / 0.16 / 0.79 |
| Newest postings (296 jobs) | 0.65 / 0.53 / 0.95 | 0.63 / 0.54 / 0.94 | 0.51 / 0.17 / 0.85 |
| Newest, unseen companies (164 jobs) | 0.63 / 0.48 / 0.94 | 0.57 / 0.40 / 0.92 | 0.53 / 0.17 / 0.88 |

- The confidence is off by about 4 points on average (9 before). `1500-2000` stays the weakest
  class: right about 28% of the time when predicted. The design was chosen using these same jobs,
  so expect slightly lower scores on new data.
- Output: `data/models/salary_bracket_*` (model, metrics, predictions) and the table
  `core.job_salary_prediction`. Estimates are kept apart from stated salaries in
  `core.fact_job` and from Adzuna's own estimates; show them as "estimated" and consider
  filtering on `confidence`.

The daily pipeline retrains the model and refreshes the table (step `salary_model`), exports
`jobs.json` and the analytics files, then imports `jobs.json` into the web app's database
(step `import_app`, which runs `npm run import:jobs` in the folder above `APP_DATA_DIR`).

## Model analysis

```
python -m src.models.weak_seniority     seniority classifier trained on the rules' labels
python -m src.models.learning_curves    would more labeled data help?
python -m src.models.explain_salary     what the salary model relies on
```

Outputs: `data/models/{weak_seniority,learning_curves,salary_explanation}*` and figures in
`data/models/figures/`.

**Weak supervision.** A TF-IDF + class-balanced logistic regression is trained on 7,170 postings
labeled by the rules (no hand labels); the fresh test postings and their reposts are left out,
and the class balancing and the fallback threshold were chosen on the development postings. On the
fresh test set (150 random postings, reviewed labels):

| Seniority | Accuracy | Macro F1 |
|---|---|---|
| Rules | 0.880 | 0.695 |
| Model trained on the rules' labels | 0.820 | 0.571 |
| Rules, then this model where the rules find no level | 0.860 | 0.675 |
| TF-IDF trained on 236 hand labels | 0.793 | 0.288 |

It is the best learned model (twice the macro F1 of hand labels, more accurate than the local LLMs
alone) but it cannot beat the rules it learns from: the postings where the rules miss a level are
labeled 'unspecified' in its training data. As a fallback it changed 3 answers, all wrongly
(a level guessed from the type of job). The rules stay the method used.

**Learning curves and validation curve** (accuracy and log loss, on training and validation
postings; run of 2 December 2026, 1,646 salary postings). Salary model, company-grouped
cross-validation with 10% to 100% of the training companies:

| Final model | 10% of companies | 50% | 100% |
|---|---|---|---|
| Validation accuracy | 0.590 | 0.617 | 0.628 |
| Training / validation log loss | 0.39 / 1.04 | 0.44 / 0.91 | 0.47 / 0.88 |

It overfits moderately, and the gap narrows with more data while the validation loss is still
falling slowly. The previous logistic regression overfits much more (training loss 0.24,
validation 0.96). Validation curve over C: underfitting at C = 0.01 (losses 0.93 / 0.98),
overfitting from C = 10 (training accuracy 1.00, validation loss 1.07 to 1.42), lowest validation
loss at C = 0.3 (0.879), practically equal to the C = 0.5 used (0.883, best validation accuracy).
Seniority: a model on hand labels stays at the majority-class level up to 236 labels; on the
rules' labels it improves with more postings (macro F1 0.22 to 0.64 with 5,892). Its overfitting
gap (training vs held-out rule labels) shrinks from 0.37 to 0.14, but the gap between held-out rule
labels and hand labels stays at about 0.23: more rule-labeled data makes a better copy of the rules,
not a better model than them. `python -m src.models.learning_curves --plot-only` redraws the figures.

**What drives the salary model.** Shuffling a group of features on held-out postings costs exact
accuracy: experience asked 7.5 points, contract types 7.2 (SIVP and internships lower the bracket,
freelance and CDI raise it), job category 2.2, education 1.3, region 1.2; title and description
about 1 point each, because they carry overlapping information (shuffling one leaves the other).
Pay-raising words and categories include *responsable*, *directeur*, *sales*, *consultant*, call
centres, human resources and business development; *technicien*, *agent*, *assistante*,
*vendeur/vendeuse* and teaching lower it. These are the model's associations, not causes.

## Folder structure

```
config.py            paths and settings
run_daily.bat        entry point for Windows Task Scheduler
sql/                 database schema, analytics views, dashboard role
src/
  collection/        Tanitjobs URLs and pages, Adzuna API
  parsing/           parse_job.py (one page), parse_all.py (batch + cleaning + report)
  common/            sector mapping
  database/          schema setup, loading, extraction, summaries
  extraction/        rules.py (dictionary and rules), llm_extract.py (Ollama)
  evaluation/        labeling samples and scoring
  models/            train_classifiers.py (rules vs trained models), train_salary.py (salary bracket)
  quality/           data-quality checks
  export/            JSON exports and web app import
  pipeline/          run_daily.py
data/
  raw/               downloaded pages, never edited (not in git)
  interim/           URL list, API call log, Adzuna categories
  processed/         clean dataset
  reference/         sector mappings
  gold/              hand-labeled samples
  extracted/         LLM predictions on the labeled samples
  models/            trained models, metrics, predictions
exports/             JSON files read by the web app
docs/                project notes and experiment log
```

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Scraping rules followed

- robots.txt read first: job pages are allowed; search-parameter URLs and CV pages are never used.
- 1 request every 3 seconds, honest User-Agent with a contact email, resumable, stops after repeated errors.
- Raw pages are saved once so parsing can be improved without contacting the site again.
