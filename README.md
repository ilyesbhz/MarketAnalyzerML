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

The two branches are independent: if a step of one fails, the rest of that branch is skipped and the
other still runs. An offer counts as active (in the dashboards, the export and the web app) if it was
seen in its source's last 3 days (Tanitjobs) or 14 days (Adzuna) of collection, counted back from that
source's last successful run, not from today. A source that stops updating therefore keeps its last
offers instead of disappearing, while the quality checks warn that it is stale. After 30 days without a
collection, the source counts as gone. This happened on 17 December 2026: Tanitjobs turned `sitemap.xml`
into an index of sitemaps, the URL step failed, and the export then dropped every Tunisian offer.
`get_urls` now follows the index to the job sitemap.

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
are left out of the seniority score: management is stored separately (`is_managerial`).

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
from the type of job. Using an LLM only where the rules find no level gives no gain. On tools,
qwen3.5:9b alone ties the dictionary (F1 0.80 against 0.79 before the additions) but takes 6.9 s
per job. Adding qwen2.5's tools to the rules raised recall (0.82 to 0.91) but lowered precision
(0.77 to 0.65), with company names, standards and topics. The stored seniority and tools therefore
come from the rules only. On management the LLMs are slightly ahead: qwen3.5:4b finds all 26
managers with 2 false alarms, against 24 with 4 for the title rule. 26 managers are too few to decide,
so the two were compared on every posting where they disagree (next section): the LLM wins, and the
stored `is_managerial` now comes from it. The LLM also gives the skills, and qwen3.5:4b is used: the
fastest of the three, and the best on seniority and management.

**Management: title rule against the LLM on all their disagreements (28 December 2026).** Where two
methods give the same answer, both are right or both are wrong, so only their disagreements can
change which one is better. Labeling all of them gives the exact accuracy difference over the whole
database. A random sample can't: 500 random postings hold only about 20 disagreements.

```
python -m src.evaluation.make_management_sample --create      sample, blind sheet, annotator files
python -m src.evaluation.make_management_sample --agreement   annotator A vs B, author vs both
python -m src.evaluation.make_management_sample --review      author's second look at the differences
python -m src.evaluation.make_management_sample --merge       final labels: data/gold/management_labels.csv
python -m src.evaluation.make_management_sample --score       result: data/models/management_comparison.json
```

The title rule and qwen3.5:4b agree on 9,425 of the 9,832 extracted Tunisian postings (95.9%).

- **The sample:** all 407 disagreements, in random order and with neither method's answer shown.
  282 are called managers by the rule only, 125 by the LLM only.
- **The labels:** yes, no, or *unclear* when the title has a management word but the text doesn't show
  whether there is a team or a department to run.
- **Who labeled:** two blind Claude annotators labeled them, by the Legend. Both labeled 50 shared
  postings, and the author labeled the same 50 blind.
- **Agreement:**
  - The annotators agree on 47 of the 50 shared postings (κ = 0.91).
  - The author's blind labels agree much less with them (κ = 0.17 and 0.23).
  - After reading the annotators' quotes, the author took their label on 25 of the 27 differences.
    So the reviewed agreement (κ = 0.94 and 0.97) is not an independent check.
- **Final labels:** 162 yes, 160 no, 85 unclear.

| Unclear postings | Postings | Rule right | LLM right | Exact McNemar p | LLM minus rule, over all 9,832 |
|---|---|---|---|---|---|
| Left out | 322 | 85 | **237** | 9 × 10⁻¹⁸ | +1.6 points |
| Counted as managers | 407 | 164 | **243** | 1 × 10⁻⁴ | +0.8 points |
| Counted as not managers | 407 | 91 | **316** | 3 × 10⁻³⁰ | +2.3 points |

The LLM wins in every case, and also on the postings never labeled or read before: 178 against 63
on the 241 that are not unclear.

- **The rule's errors are mostly false alarms:** 139 of the managers only the rule finds are not
  managers, against 21 for the LLM. They're typically a "responsable" title for a one-person job
  ("recrute un technicien").
- **The LLM also finds more managers:** 98 that the rule misses, against 64 the other way, from
  phrases such as "encadrer une équipe".
- **Two Legend gaps stay open:** a chef de rang who directs the commis (labeled a manager from the
  text) and HSE supervisors. They cover about 7 postings, against a margin of at least 79.

`reapply_rules` now stores the LLM's answer (`combine_managerial` in `rules.py`). The title rule is
the fallback for postings saved with rules only, when Ollama is down or the answer can't be parsed.
The stored flag changed on exactly the 407 postings. The salary model and the seniority decision tree
still use the title rule as an input feature.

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
says "debutant ou avec experience", unspecified by the Legend, labeled junior). The active-learning
additions (below) take the fresh test to 0.860 (the posting lost says "au moins deux (2) ans
d'experience", labeled unspecified) and the development set to 0.890 (0.886 after the "avec ou sans
expérience" fix, see the third held-out set below). Open choice: "premiere
experience" still counts as junior when no years are asked.

**500 held-out postings for seniority per level** (`make_level_sample --batch2`, then
`llm_extract --gold --set level2` and `make_level_sample --table level2`): postings that mention a
level or years, drawn after the rule changes above. 400 were labeled by an LLM annotator (Claude) with
the Legend, blind to the methods' answers; 100 by the author, blind to the annotator
(`--agreement`: 89/100 identical, Cohen's kappa 0.846, all 11 disagreements due to two Legend rules
and settled by the Legend).

| Level (postings) | Rules recall [95% CI] / precision | qwen3.5:4b recall [95% CI] / precision |
|---|---|---|
| intern (28) | 0.93 [0.77-0.98] / 1.00 | 1.00 [0.88-1.00] / 0.97 |
| junior (85) | 0.99 [0.94-1.00] / 0.76 | 0.92 [0.84-0.96] / 0.94 |
| mid (70) | 0.97 [0.90-0.99] / 1.00 | 0.81 [0.71-0.89] / 0.74 |
| senior (83) | 0.98 [0.92-0.99] / 1.00 | 0.54 [0.44-0.65] / 0.54 |
| unspecified (234) | 0.89 [0.84-0.92] / 0.97 | 0.60 [0.54-0.66] / 0.92 |
| accuracy / macro F1 | 0.934 / 0.944 | 0.698 / 0.659 |

These are the rules after the active-learning additions, three fixes found on this set (see Active
learning below) and one found on the third held-out set ("avec ou sans expérience", which fixes 2
postings here and played no part in choosing it). Before them, the same postings scored 0.904 / 0.917,
0.922 / 0.936 after the additions alone and 0.930 / 0.942 before the last fix. The rules' 27 false
juniors: 12 more "beginners welcome" wordings, 7 postings inviting beginners and experienced people
("nouvellement diplômé(e), débutant(e) motivé(e) ou professionnel(le) actif(ve)"), 7 "une première
expérience est un atout", 1 junior to be mentored. Not fixed, so they stay held out.

**Learned seniority classifier** (`python -m src.models.seniority_classifier`): trained on 556 hand
labels outside the 500 (and optionally 7,429 rule labels), tested once on the 500.

| Method | Accuracy | Macro F1 |
|---|---|---|
| Rules | 0.934 | 0.944 |
| TF-IDF + logistic regression, full text | 0.598 | 0.514 |
| Same on "experience sentences" (title + sentences about experience, years, level) | 0.734 | 0.716 |
| Same + 7,429 weak (rule) labels | 0.882 | 0.885 |
| Rules + that model when p >= 0.95 (threshold from training CV) | 0.932 | 0.944 |
| Sentence embeddings (multilingual-e5-base), hand + weak labels | 0.710 | 0.744 |
| Embeddings + TF-IDF, hand + weak labels (`seniority_embeddings`) | 0.870 | 0.878 |
| Rules + that model when p >= 0.95 | 0.932 | 0.944 |
| CamemBERT fine-tuned, hand + weak labels (`seniority_finetune`, GPU, mean ± std of 3 seeds) | 0.917 ± 0.022 | 0.922 |
| Rules + CamemBERT (threshold per seed, from its validation postings) | 0.927 ± 0.014 | 0.936 |
| qwen3.5:4b | 0.698 | 0.659 |

All models are trained on the labels of the current rules (after the active-learning additions
below and the later fixes), on the postings collected up to 10 December 2026 (8,874), like the earlier
results; the 613 postings collected on 18 December are not in them. Fine-tuned CamemBERT
(almanach/camembert-base, 3 epochs, ~7 min per seed on an RTX 4050, CUDA build of PyTorch needed) comes
close to the rules without beating them on average. GPU training is not exactly repeatable, so it is
trained with seeds 0, 1 and 2 on the same split: 0.886, 0.928 and 0.936, mean 0.917 ± 0.022 against
0.934 for the rules (95% CI of the seed-averaged difference -0.038 to +0.003): the gap is smaller than
the spread between seeds, a tie. One seed beats the rules by one posting. The previous run of the same
seeds, on the labels of the rules before the "avec ou sans expérience" fix, gave 0.906, 0.878 and 0.928
(0.904 ± 0.020 against 0.930, CI -0.045 to -0.007, below the rules): over the six runs CamemBERT
averages 0.911, about 2 points below the rules, and the run moves the result as much as the labels do.
The 112 validation postings are too few to choose the epoch (6 of the 9 epochs tie at 0.920). Combined
with the rules it gives 0.927 ± 0.014 (CI -0.025 to +0.009, a tie): two seeds break more rule answers
than they fix (18 against 5, 11 against 10), one fixes more (16 against 13). The rules + TF-IDF hybrid
gives 0.932 (CI -0.010 to +0.004). Per-seed test predictions are in
`data/models/seniority_finetune_predictions.csv`. Retrained on the same postings, the TF-IDF model scores
0.864 with the earlier rules' labels and 0.882 with the current ones.

Embeddings alone blur the exact numbers that decide a level ("3 ans" vs "5 ans"); joined to TF-IDF
they do not help (0.870 against 0.882 without them) (`sentence-transformers` is needed).

**Active learning** (`python -m src.models.active_learning --query`, then `--train`, GPU). Query by
committee: label next the postings where the rules and CamemBERT disagree. CamemBERT's predictions on
the 7,429 rule-labeled pool postings are cross-fitted (two halves split by company, each predicted by
a model trained on the other half and the hand labels). They disagree on 215 postings (2.9%). 200 of
them and 100 random pool postings were labeled blind, in one shuffled sheet
(`data/gold/active_labels.csv`; the group of each posting is in `data/models/active_learning_key.csv`).

| Sample | Rules right | CamemBERT right | Neither | Rule label wrong (95% CI) |
|---|---|---|---|---|
| 200 disagreements | 115 | 76 | 9 | 42.5% [35.9, 49.4] |
| 100 random pool postings | 97 | 97 | 3 | 3.0% [1.0, 8.5] |

The query finds wrong weak labels 14 times as often as random labeling. The rules miss levels written
in words or months ("au moins dix ans", "minimum un an", "6 mois"), "senior" after the job name in
the text, and graduate wordings ("récemment diplômé(e)"); CamemBERT calls junior postings that only
welcome beginners. The 3 random errors are shared by both ("une première expérience" read as junior),
so no disagreement points to them.

The new labels then replace the weak labels of their postings and CamemBERT is fine-tuned again
(3 seeds each, mean ± std, on the 500; `data/models/active_learning_metrics.json`):

| New labels | CamemBERT accuracy | Rules + CamemBERT accuracy |
|---|---|---|
| none | 0.891 ± 0.003 | 0.899 ± 0.010 |
| 100 random postings | 0.893 ± 0.004 | 0.899 ± 0.003 |
| 100 disagreements | 0.897 ± 0.014 | 0.903 ± 0.016 |
| 200 disagreements | 0.899 ± 0.020 | 0.907 ± 0.009 |

Every gain is within the spread between seeds (the rules at the time: 0.904), so 200 labels do not
measurably improve the model. Each finished run is appended to `data/models/active_learning_runs.jsonl`,
so a stopped `--train` resumes where it was. The labels' main use was diagnostic: a hand label corrects
one posting, a rule corrects every posting written the same way. They found a bug in the years pattern
("fort de plus de 100 ans d'innovation" was read as "00 ans", i.e. 0 years, so junior), and the
wordings the rules missed were then added to `src/extraction/rules.py`:

- typographic apostrophes ("d’expérience"), years in words ("au moins trois ans", "moins d'un (1) an"),
  months next to "expérience" ("6 mois d'expérience", "0 à 12 mois"), "2–3 ans" and "1 ou 2 années";
- "senior" after the job name ("recrute un(e) responsable export senior", "s'adresse à un professionnel
  senior"), plurals in the title ("Stagiaires", "Juniors"), "récemment / nouvellement diplômé(e)",
  "Jeune chef de projet", "recherche un(e) stagiaire";
- juniors the hire will coach ("mentor junior engineers") no longer cancel "Senior" in the title;
  "ni un stage ni un poste pour débutant" and "les candidatures sans expérience ne seront pas
  étudiées" are refusals; children's ages, a contract's length and the company's own experience
  ("agence ... avec plus de 10 ans d'expérience") are not experience; "5 ans d'expérience" counts even
  when a founding date follows;
- a level word in the title wins over years ("Comptable junior ... 2 à 3 ans") and over an internship
  mentioned in the text.

| Labels | Before | After | Fixed / broken |
|---|---|---|---|
| 500 held-out postings | 0.904 (macro F1 0.917) | 0.922 (macro F1 0.936) | 12 / 3 (exact McNemar p = 0.035) |
| 556 development hand labels | 0.897 | 0.896 | 3 / 4 |
| 300 active-learning labels (not held out) | 0.737 | 0.957 | 67 / 1 |

115 of 8,874 postings change level, mostly from unspecified to junior (39), senior (24) or mid (15).
Each change was made for an active-learning, development or unlabeled posting. The test scores were
printed at each step, which may have guided where to look, so a third held-out set was drawn (below).
Three misses seen this way were first left in place, then fixed on request:
- "débutant ou première expérience" was read as both levels: "première expérience" no longer counts
  as the experienced side. It changes 3 of 8,874 postings: 2 test postings, both now right (0.926,
  macro F1 0.939), and one unlabeled posting.
- "junior motivé (1–2 ans d'expérience) ou profil confirmé (3–5 ans)" was read as junior: "junior ...
  ou (profil) confirmé / expérimenté / senior" now invites both levels. It changes 1 posting, the
  test posting, now right.
- "développeurs web, expérimentés ou débutants" was read as junior: the reverse order of "débutants
  ou expérimentés" ("expérimenté(e)s / confirmé(e)s ... ou / et ... débutant(e)s") now invites both
  levels too. It changes 2 postings: the test posting, now right, and one unlabeled posting ("que tu
  sois expérimenté(e) ou débutant(e)").

Together they bring the test set to 0.930 (macro F1 0.942; 4 test postings fixed, 0 broken) and
change no development, active-learning or fresh label. As they were found on the test set, those 4
postings are no longer held out: 0.922 is the score of the changes chosen elsewhere. The 4 development losses are labels that depart from the Legend: a "3–6 years" range labeled
by its upper end, "au moins deux (2) ans" labeled unspecified, "débutant(e)s ou expérimenté(e)s"
labeled junior, and a junior post that also accepts PFE interns labeled intern. A later fix, found on
the third held-out set ("avec ou sans expérience", see below), brings this set to 0.934 (macro F1
0.944; 2 more postings fixed, 0 broken). The other models in this README were retrained on the current
rules' weak labels; the active-learning runs above used the old ones.

**A third held-out set** (`make_level_sample --batch3`, 17 December 2026; `--agreement level3`,
`--table level3`, `--reweight`): 500 postings that mention a level or years, never labeled and never
read while the rules were developed (`data/gold/read_during_rule_dev.csv` lists the 28 read ones; reposts
of labeled postings left out). Two blind Claude annotators labeled 250 each from the title and the
experience sentences; on 100 postings both labeled they agree 99 times (kappa 0.987). The author labeled
a random 100 blind from the full text: 88/100 identical to the annotators (kappa 0.838). 10
disagreements were settled by the Legend (6 of them "débutant accepté" or "avec ou sans expérience"
labeled junior by the author); in the 2 Legend gaps the author's label stands ("une première expérience
... vivement souhaitée; les jeunes diplômées ... encouragées" = unspecified; a junior title offered as
"stage PFE ou SIVP" = intern).

| Level (postings) | Rules recall [95% CI] / precision | qwen3.5:4b recall [95% CI] / precision |
|---|---|---|
| intern (39) | 1.00 [0.91-1.00] / 1.00 | 0.97 [0.87-1.00] / 1.00 |
| junior (83) | 1.00 [0.96-1.00] / 0.78 | 0.87 [0.78-0.92] / 0.96 |
| mid (72) | 1.00 [0.95-1.00] / 0.97 | 0.81 [0.70-0.88] / 0.68 |
| senior (71) | 1.00 [0.95-1.00] / 1.00 | 0.51 [0.39-0.62] / 0.46 |
| unspecified (235) | 0.89 [0.85-0.93] / 1.00 | 0.57 [0.50-0.63] / 0.89 |
| accuracy / macro F1 | 0.950 [0.927-0.966] / 0.962 | 0.674 / 0.635 |

The rules score 0.950 both on the author's 100 and on the annotators' 400 (0.920 on the author's labels
before the disagreements were settled), and beat the LLM on 158 postings against 20 (exact McNemar
p < 1e-26). All 25 errors are unspecified postings read as a level: 13 invite both levels (6 of them
"avec ou sans expérience"), 5 only welcome beginners, 3 "première expérience", 3 are negations or names
("pas pour un débutant", the company "Junior Robotics"), 1 lists several roles.

Fixed afterwards, on request: "avec ou sans expérience" was read as junior, because "sans expérience" is
a junior wording; it now invites both levels, like "débutants ou expérimentés". It changes 32 of 8,874
postings, all from junior to unspecified (the 23 unlabeled ones were read and follow the Legend; they
are added to `read_during_rule_dev.csv`). It fixes the 6 postings of this set (0.962, macro F1 0.970),
which are therefore no longer held out: 0.950 stays this set's clean score. On the earlier test set,
which played no part in choosing the fix, it fixes 2 postings and breaks none (0.934, macro F1 0.944).
It breaks 1 development label, which reads "les jeunes diplômés ... sont les bienvenus" as junior
(0.896 to 0.894), and changes no fresh or active-learning label. The other 19 errors were not fixed.

**This set is easier than the market, because of active learning.** The rules of 106f082, 9ba17a5 and
dffcfa1 (before the fix above) give the same answer on all 500 postings, and the 106f082 rules score 0.950 here against 0.904 on
the 500 earlier test postings. Active learning had labeled, and so taken out of the pool, 132 of the 141
targeted postings where the rules and CamemBERT disagree: 11.3% of the targeted pool, where the
query-time rules were right only 69% of the time. This set holds 4 of them (0.8%), so it measures the
rules where both methods agree. (The 10 pool postings whose answer changed between rule versions were
also left out, as read during development; that inflates the score by about 0.2 points.) Weighting the
two parts back to their shares of the pool (`data/models/level3_reweighted.json`, which holds the
query-time and current rules):

| Rules | "Agree" part (this set, 496) | "Disagree" part (active-learning labels, 132) | Targeted pool |
|---|---|---|---|
| at the active-learning query (106f082) | 0.950 | 0.689 | 0.920 [0.901-0.940] |
| dffcfa1, before the fix above | 0.950 | 0.932 (in-sample: the rules were changed on these labels) | 0.948 [0.930-0.965], an upper bound |
| current, after the fix above | 0.962 (in-sample: fixed on these labels) | 0.932 (in-sample) | 0.958 [0.943-0.974], an upper bound |

0.920 agrees with the 0.904 [0.875-0.927] measured on the earlier test postings, which were drawn before
active learning and stay the unbiased test set. The rules before the fix above lie between 0.92 and 0.95 on the
targeted postings; the current rules' upper bound, 0.958, is in-sample on both parts, so they lie between
0.92 and 0.96. On the postings where the rules and CamemBERT agree, they miss no stated level
(265 of 265); their errors are false juniors.

## Salary models: complete evaluation

`python -m src.models.evaluate_salary` (bracket classifier, 1,777 postings, 5-fold CV grouped by
company, mean ± std over the folds):

| Metric | Final (mixed ordinal) | Previous (logistic regression) | Majority class | Final better on |
|---|---|---|---|---|
| Accuracy | 0.642 ± 0.050 | 0.622 ± 0.036 | 0.483 | 4 / 5 folds |
| Macro F1 | 0.536 ± 0.071 | 0.502 ± 0.039 | 0.162 | 4 / 5 |
| ROC-AUC (one vs rest) | 0.827 ± 0.021 | 0.815 ± 0.022 | 0.500 | 5 / 5 |
| Log loss | 0.868 ± 0.076 | 0.941 ± 0.096 | 14.29 | 5 / 5 |
| RMSE (brackets) | 0.763 ± 0.068 | 0.844 ± 0.062 | 1.278 | 5 / 5 |
| Within one bracket | 0.945 ± 0.015 | 0.912 ± 0.018 | 0.790 | 5 / 5 |
| Calibration error | 0.071 ± 0.016 | 0.101 ± 0.032 | 0.517 | 4 / 5 |

Decision rule: a gap smaller than one fold standard deviation is a tie, and the simpler model wins a
tie. Exact accuracy and macro F1 tie (gaps 0.02 and 0.03 against std 0.05 and 0.07); the final model
is kept because it is ahead by more than one std on RMSE, within one bracket and calibration (0.033
against 0.097 over all out-of-fold predictions). Per bracket F1: 0.80, 0.58, 0.35, 0.42. Figures:
confusion matrix and ROC curves.

`python -m src.models.salary_regression` (Adzuna postings with an exact yearly salary, one model per
country, log target, 5-fold CV grouped by company, mean ± std over the folds):

| Country (postings) | Ridge RMSE | MAE | R2 | R2 (log) | Median abs. error | lambda chosen | Median baseline R2 |
|---|---|---|---|---|---|---|---|
| France (8,161) | 17,249 EUR | 9,351 | 0.362 ± 0.121 | 0.384 ± 0.196 | 14.5% | 3 (1 in one fold) | -0.058 |
| UK (15,601) | 19,030 GBP | 9,274 | 0.477 ± 0.031 | 0.570 ± 0.030 | 13.7% | 3 | -0.085 |
| Canada (2,873) | 22,623 CAD | 13,643 | 0.467 ± 0.096 | 0.535 ± 0.043 | 15.4% | 1 | -0.089 |
| Germany (293) | 26,786 EUR | 17,888 | -0.004 ± 0.261 | 0.002 ± 0.222 | 24.6% | 3 or 10 | -0.294 |

- Ridge, not plain least squares: every country has more feature columns than postings (34,574 for
  8,161 French postings), so X'X is singular. The penalty lambda (0.1 to 30) is chosen inside each
  outer training fold by an inner 3-fold company-grouped CV (nested CV), and the training and
  validation R2 of every lambda give `salary_ridge_validation_curve.png`: in France, lambda = 0.1
  gives R2 (log) 0.99 on training postings but 0.28 on other companies (overfitting), lambda = 30
  gives 0.57 and 0.31 (underfitting), the chosen lambda = 3 gives 0.83 and 0.38.
- Ridge beats gradient boosting (the better tree model) by more than one fold std and on all 5 folds
  in the UK (R2 log 0.570 vs 0.525) and Canada (0.535 vs 0.424). In France the gap to both tree
  models (0.384 vs 0.366) is far below the fold std (0.12 to 0.20): a tie, and the simpler ridge is
  kept (the script applies this decision rule).
- Gradient boosting is unstable: runs that only read the postings in another order moved its mean
  R2 (log) by up to 0.03 in France, the UK and Canada, ridge not at all. The query now sorts the postings, so results are
  reproducible.
- The French spread comes from one fold where a single company with 209 postings (median 52,000 EUR)
  is predicted at about half its pay; without it that fold scores 0.50 instead of 0.00.
- Germany is too small for a useful model.

## Salary bracket model

Tanitjobs gives salaries only as brackets (TND / month), and about 20% of postings state
one. The model predicts the bracket of the others:

```
python -m src.models.train_salary              train, evaluate, save predictions to CSV
python -m src.models.train_salary --write-db   same, and store them in the database
```

- Classes: `<1000`, `1000-1500`, `1500-2000`, `>=2000` (the small top/bottom brackets are merged).
- Features: title and description (TF-IDF), experience years, education level, category,
  region, contract types, languages. Missing experience and education are filled with the median
  of the training postings, inside the model's pipeline (a median taken on the whole file would let
  the evaluation postings leak into training). Rule-based seniority and tools were tested and did
  not improve the score; rerun that comparison with `--compare-features`.
- Model: the average of a balanced logistic regression and an ordinal one; the prediction is the
  median bracket, the confidence its probability.
- Evaluation: 5-fold cross-validation grouped by company, then a time-based hold-out (train on
  older postings, test on the newest 20%), reported for all postings and for companies the model
  has never seen. The second is closer to real use: 82% of the postings without a stated
  salary come from companies that never state one.

| Accuracy / macro F1 / within one bracket | New model | Previous (logistic regression) | Majority class |
|---|---|---|---|
| Cross-validation (1,777 jobs, fold means) | 0.64 / 0.54 / 0.95 | 0.62 / 0.50 / 0.91 | 0.48 / 0.16 / 0.79 |
| Newest postings (364 jobs) | 0.665 / 0.592 / 0.956 | 0.670 / 0.621 / 0.934 | 0.475 / 0.161 / 0.775 |
| Newest, unseen companies (204 jobs) | 0.667 / 0.568 / 0.971 | 0.676 / 0.612 / 0.956 | 0.525 / 0.172 / 0.819 |

- On exact accuracy the two learned models tie; the previous one even finds the rare high brackets a
  little more often on the newest postings (higher macro F1). The new model is kept for its smaller
  errors (more often within one bracket) and its confidence, which is off by about 3 points on
  average (10 for the previous model). `1500-2000` stays the weakest class: right about 32% of the
  time when predicted. The design was chosen using these same jobs, so expect slightly lower scores
  on new data.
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
python -m src.models.explore_data       class balance, rank correlations, Adzuna outliers
python -m src.models.selection_bias     do the postings that state a salary look like the others?
python -m src.models.decision_trees     pruned decision trees as readable baselines
python -m src.models.job_families       k-means job families from the skills and tools (unsupervised)
```

Outputs: `data/models/{weak_seniority,learning_curves,salary_explanation}*`,
`data/models/{data_exploration,selection_bias,decision_tree_metrics,job_families}.json` and figures in
`data/models/figures/`.

**Weak supervision.** A TF-IDF + class-balanced logistic regression is trained on 8,049 postings
labeled by the rules (no hand labels); the fresh test postings and their reposts are left out,
and the class balancing and the fallback threshold were chosen on the development postings. On the
fresh test set (150 random postings, reviewed labels):

| Seniority | Accuracy | Macro F1 |
|---|---|---|
| Rules (as they are now; first held-out score 0.880) | 0.860 | 0.668 |
| Model trained on the rules' labels | 0.813 | 0.597 |
| Rules, then this model where the rules find no level | 0.847 | 0.663 |
| TF-IDF trained on 236 hand labels | 0.793 | 0.288 |

It is the best learned model (twice the macro F1 of hand labels, more accurate than the local LLMs
alone) but it cannot beat the rules it learns from: the postings where the rules miss a level are
labeled 'unspecified' in its training data. As a fallback it does not help: the threshold chosen on
the development postings is 0.45, ahead of 0.5 to 0.95 by a single posting (210 against 209 of 236),
and on the fresh set it changes 4 answers, 1 rightly and 3 wrongly (0.847 against 0.860; 95% CI of
the difference -0.040 to +0.013, a tie). With the labels of the rules before the "avec ou sans
expérience" fix, every threshold from 0.4 to 0.95 tied and the fallback changed nothing. The rules
stay the method used.

**Learning curves and validation curve** (accuracy and log loss, on training and validation
postings; run of 15 December 2026, 1,777 salary postings). Salary model, company-grouped
cross-validation with 10% to 100% of the training companies:

| Final model | 10% of companies | 50% | 100% |
|---|---|---|---|
| Validation accuracy | 0.581 | 0.628 | 0.642 |
| Training / validation log loss | 0.38 / 1.04 | 0.44 / 0.91 | 0.47 / 0.87 |

It overfits moderately, and the gap narrows with more data while the validation loss is still
falling slowly. The previous logistic regression overfits much more (training loss 0.24,
validation 0.94). Validation curve over C: underfitting at C = 0.01 (losses 0.92 / 0.97),
overfitting from C = 10 (training accuracy 1.00, validation loss 1.05 to 1.40), lowest validation
loss at C = 0.3 (0.866), practically equal to the C = 0.5 used (0.868, best validation accuracy).
`python -m src.models.learning_curves --salary-only` reruns only the salary part.
Seniority: a model on hand labels stays at the majority-class level up to 236 labels; on the
rules' labels it improves with more postings (macro F1 0.18 to 0.57 with 6,439). Its overfitting
gap (training vs held-out rule labels) shrinks from 0.34 to 0.14, but the gap between held-out rule
labels and hand labels does not shrink (0.16, then 0.26): more rule-labeled data makes a better copy of the rules,
not a better model than them. `python -m src.models.learning_curves --plot-only` redraws the figures.

**What drives the salary model.** Shuffling a group of features on held-out postings costs exact
accuracy: experience asked 7.7 points, contract types 7.6, job category 4.2; the other groups 1.3 to
1.6 points each, about their variation between folds (title and description overlap, so shuffling
one leaves the other). Pay-raising words and categories include *responsable*, *sales*,
*executive*, *directeur*, call centres, business development and human resources; *agent*,
*technicien*, *assistante*, *comptable*, *vendeur/vendeuse*, finance, teaching and administration
lower it.

Odds ratios of the three "pay above 1,000 / 1,500 / 2,000 TND" logistic regressions (exp of the
coefficient, other features fixed; experience and education per year, after undoing the scaling):

| Feature (postings) | >= 1,000 | >= 1,500 | >= 2,000 |
|---|---|---|---|
| SIVP first-job contract (797) | 0.37 | 0.26 | 0.16 |
| CDI (1,276) | 3.75 | 1.70 | 1.20 |
| Freelance (118) | 3.63 | 2.98 | 3.14 |
| One more year of experience asked | 2.11 | 1.71 | 1.69 |
| One more year of study asked (Bac+N) | 1.37 | 1.31 | 1.19 |
| Call centres (222) | 5.50 | 2.19 | 1.52 |
| German (31) | 3.03 | 2.46 | 1.02 |
| Arabic (716) | 0.64 | 0.57 | 0.58 |

They are conditional on everything else in the posting (words included) and shrunk toward 1 by the
regularisation: the model's associations, not causes. All of them, for fields in at least 30
postings, are printed by `explain_salary` and saved in `salary_explanation.json`.

**Data exploration** (`explore_data`, run of 15 December 2026).
- Brackets: 858 / 546 / 198 / 175 postings (48% / 31% / 11% / 10%). Always answering `<1000` already
  gives 0.483 accuracy, so models are also compared on macro F1 and per-bracket scores, and the
  multinomial part of the salary model uses `class_weight="balanced"`.
- Spearman correlation with the bracket: experience asked 0.54, education 0.26, description length
  0.30 (Pearson within 0.02 of each). Within SIVP postings education drops to 0.16 (0.36 for the
  others): 68% of SIVP postings pay under 1,000 TND, so the bracket has little room to vary.
- Adzuna outliers: the IQR rule on the log salary, per country, flags 1,110 postings (France 42 low /
  379 high, UK 166 / 476). Most are real: doctors, lawyers, directors and contractors at the top,
  part-time jobs at the bottom. The fixed 8,000-400,000 bounds of `salary_regression` remove only 94
  of them (83 UK postings, 72 at exactly 5,000 GBP, and 11 above 400,000); the rest are kept.
  Figure `adzuna_salary_outliers.png`.

**Selection bias** (`selection_bias`). The 1,777 postings that state a bracket ask for less than the
6,832 others (experience 1.17 vs 1.80 years, education Bac+2.37 vs 3.14, SIVP 45% vs 35%), and a
classifier tells the two groups apart with ROC-AUC 0.74 (company-grouped CV). Each labeled posting is
reweighted by P(not stated | x) / P(stated | x), clipped to [0.1, 10] (effective sample 1,036 of
1,777); `SalaryMix.fit` takes an optional `sample_weight` for this. Same folds as `evaluate_salary`:

| Salary model | Accuracy | Reweighted accuracy | Macro F1 | MAE (brackets) |
|---|---|---|---|---|
| Final model | 0.642 ± 0.050 | 0.607 ± 0.053 | 0.536 | 0.426 |
| Trained with the weights | 0.622 ± 0.043 | 0.594 ± 0.064 | 0.509 | 0.446 |

Training with the weights is worse on every measure, so the model is unchanged; the reweighted score
estimates its accuracy on postings like the ones without a salary (about 0.61). Those postings
probably pay more: the mean predicted probability of `>=2000` is 17% on them, against 9.8% among the
stated brackets (counting predicted brackets gives 11%: the median decision pulls toward the middle).
All of this assumes equal pay for equal features in both groups, which the data cannot check.

**Decision trees** (`decision_trees`): cost-complexity pruning, alpha chosen by 5-fold CV. Seniority,
on the evidence the rules read, learned from the 556 hand labels and tested on the 500 held-out
postings:

| Seniority | Leaves | CV accuracy | Test accuracy | Same answer as the rules |
|---|---|---|---|---|
| Rules | - | - | 0.934 | - |
| Unpruned tree | 38 | 0.879 ± 0.045 | 0.882 | 93.2% |
| Pruned, best CV accuracy | 7 | 0.883 ± 0.047 | 0.898 | 93.8% |
| Pruned, smallest within one std | 4 | 0.840 ± 0.029 | 0.710 | 75.0% |

The 7-leaf tree (`seniority_tree.png`) relearns the rules (no years asked: junior word -> junior, intern
title -> intern, 'senior' title -> senior; years: up to 1 junior, 2-3 mid, 4+ senior, where the rules
say 5+) but stays below them (accuracy difference 95% CI -0.058 to -0.014). The 4-leaf tree drops
'senior' in the title and every split on the years (any number of years -> mid): years are asked in
72 of the 556 hand labels but 145 of the 500 test postings.
Salary bracket, structured fields only, alpha by nested grouped CV (`salary_tree.png`): accuracy
0.579 ± 0.032, macro F1 0.406, ROC-AUC 0.741, against 0.608 / 0.513 / 0.807 for the final model on the
same fields and 0.642 / 0.536 / 0.827 with the text too.

**Job families** (`job_families`, unsupervised). Each Tunisian posting's skill list (from the LLM) and
tools (from the dictionary) are encoded as one sentence by multilingual-e5-base (cached in
`data/models/embeddings_skills_e5_base.npz`, not in git), then grouped by k-means. Title, sector and
salary are not used, so they can check the groups. k is chosen by a rule fixed before looking at the
groups: among the k whose partitions agree across 5 random starts (mean adjusted Rand index >= 0.90),
the best mean silhouette. On 7,873 postings (16 December 2026) that gives k = 12 (silhouette 0.071,
stability 0.90); k = 15 has a higher silhouette (0.076) but changes with the random start (0.77).
A bag of skill phrases (TF-IDF + SVD) puts 44% of the postings in one group, so embeddings are used.

| Family | Postings | States a salary | >= 1,500 TND (of those) |
|---|---|---|---|
| Quality and production management | 926 | 11% | 46% |
| Construction and technical sites | 923 | 17% | 20% |
| Administration and HR | 827 | 25% | 20% |
| B2B sales | 795 | 21% | 32% |
| Mixed (short or unusual skill lists) | 744 | 25% | 18% |
| Logistics and stock | 610 | 18% | 15% |
| Shop sales and customer advice | 604 | 39% | 9% |
| Accounting and finance | 599 | 17% | 12% |
| Maintenance | 500 | 13% | 17% |
| Soft skills only (call centres, teaching) | 469 | 30% | 27% |
| Software development | 444 | 14% | 40% |
| Digital marketing | 432 | 25% | 18% |

Agreement with the 23 sectors: NMI 0.21, ARI 0.12 (a sector says where one works, a family what one
does). The family of each posting is in `data/models/job_families.csv`; the figure
`job_families_k.png` shows the choice of k.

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
  models/            train_classifiers.py (rules vs trained models), train_salary.py (salary bracket),
                     evaluation and analysis scripts (see Model analysis)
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
