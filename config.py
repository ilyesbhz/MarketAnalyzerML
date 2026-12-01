"""Central place for every path and setting. Edit USER_AGENT once, here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# --- folders ---
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"              # downloaded pages (.html.gz), never edited
INTERIM_DIR = DATA / "interim"      # URL list, logs
PROCESSED_DIR = DATA / "processed"  # clean dataset
GOLD_DIR = DATA / "gold"            # evaluation sample + reviewed labels
EXTRACTED_DIR = DATA / "extracted"  # LLM predictions on the labeled samples
MODEL_DIR = DATA / "models"

# --- files ---
JOB_URLS = INTERIM_DIR / "job_urls.json"
GONE_LOG = INTERIM_DIR / "gone.log"
JOBS_CLEAN_CSV = PROCESSED_DIR / "jobs_clean.csv"
GOLD_SAMPLE_CSV = GOLD_DIR / "gold_sample.csv"

# --- scraping ---
SITEMAP_URL = "https://www.tanitjobs.com/sitemap.xml"
# Put your real contact email here (polite scraping standard)
USER_AGENT = "Mozilla/5.0 (academic project; contact: ilyeszhb@gmail.com)"
SCRAPE_DELAY = 3            # seconds between requests
MAX_CONSECUTIVE_ERRORS = 5  # stop after this many errors in a row

# --- Adzuna (global module) ---
ADZUNA_RAW_DIR = RAW_DIR / "adzuna"
ADZUNA_CATEGORIES_JSON = INTERIM_DIR / "adzuna_categories.json"
ADZUNA_CALLS_LOG = INTERIM_DIR / "adzuna_calls.json"
# Countries collected every day, in this order (the last one loses calls first if retries use the
# budget). The UK ('gb') was collected until 30 November 2026; its postings stay in the database.
ADZUNA_COUNTRIES = ["fr", "ca", "de"]
# The largest categories of each country, ranked on 29 November 2026: by France's own counts for
# France, by the average share in France and the UK for Canada and Germany.
_LARGEST = ["other-general-jobs", "hospitality-catering-jobs", "healthcare-nursing-jobs",
            "engineering-jobs", "it-jobs", "trade-construction-jobs", "teaching-jobs", "sales-jobs",
            "logistics-warehouse-jobs", "accounting-finance-jobs", "domestic-help-cleaning-jobs",
            "hr-jobs", "graduate-jobs", "social-work-jobs", "manufacturing-jobs", "travel-jobs",
            "consultancy-jobs", "admin-jobs", "retail-jobs", "property-jobs", "maintenance-jobs",
            "pr-advertising-marketing-jobs", "customer-services-jobs"]
ADZUNA_CATEGORY_SUBSET = {
    "fr": ["other-general-jobs", "hospitality-catering-jobs", "healthcare-nursing-jobs",
           "trade-construction-jobs", "hr-jobs", "graduate-jobs", "accounting-finance-jobs",
           "logistics-warehouse-jobs", "engineering-jobs", "it-jobs", "manufacturing-jobs", "sales-jobs",
           "domestic-help-cleaning-jobs", "property-jobs", "consultancy-jobs", "maintenance-jobs",
           "teaching-jobs", "admin-jobs", "scientific-qa-jobs", "customer-services-jobs",
           "social-work-jobs", "retail-jobs", "pr-advertising-marketing-jobs", "energy-oil-gas-jobs"],
    "ca": _LARGEST[:23],
    "de": _LARGEST[:21],
}
ADZUNA_DAILY_BUDGET = 70       # max HTTP calls per day: 24 + 23 + 21 = 68, plus 2 for retries
ADZUNA_RESULTS_PER_PAGE = 50
ADZUNA_DELAY = 3               # seconds between calls

# --- LLM extraction (Ollama) ---
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen3.5:4b"
GOLD_LABELS_CSV = GOLD_DIR / "gold_labels.csv"

# --- trained models ---
CLASSIFIER_BUNDLE = MODEL_DIR / "job_text_classifiers.joblib"
TOOLS_RULE_ERRORS = MODEL_DIR / "tools_rule_errors.csv"
SALARY_MODEL = MODEL_DIR / "salary_bracket_model.joblib"
SALARY_PREDICTIONS = MODEL_DIR / "salary_bracket_predictions.csv"
SALARY_METRICS = MODEL_DIR / "salary_bracket_metrics.json"
