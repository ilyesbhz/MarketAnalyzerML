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
# Each country's largest categories by their own number of postings, largest first (collected in
# this order, so a short budget drops the smallest). France ranked on 29 November 2026; Canada and
# Germany on 4-5 December 2026 from their first days of collection plus a one-off measure of 6
# dropped categories, which replaced the smallest ones (Canada: graduate, property, other/general;
# Germany: maintenance, travel).
ADZUNA_CATEGORY_SUBSET = {
    "fr": ["other-general-jobs", "hospitality-catering-jobs", "healthcare-nursing-jobs",
           "trade-construction-jobs", "hr-jobs", "graduate-jobs", "accounting-finance-jobs",
           "logistics-warehouse-jobs", "engineering-jobs", "it-jobs", "manufacturing-jobs", "sales-jobs",
           "domestic-help-cleaning-jobs", "property-jobs", "consultancy-jobs", "maintenance-jobs",
           "teaching-jobs", "admin-jobs", "scientific-qa-jobs", "customer-services-jobs",
           "social-work-jobs", "retail-jobs", "pr-advertising-marketing-jobs", "energy-oil-gas-jobs"],
    "ca": ["accounting-finance-jobs", "engineering-jobs", "trade-construction-jobs", "travel-jobs", "it-jobs",
           "healthcare-nursing-jobs", "sales-jobs", "hospitality-catering-jobs", "part-time-jobs",
           "retail-jobs", "logistics-warehouse-jobs", "pr-advertising-marketing-jobs", "admin-jobs",
           "teaching-jobs", "customer-services-jobs", "manufacturing-jobs", "domestic-help-cleaning-jobs",
           "social-work-jobs", "hr-jobs", "legal-jobs", "scientific-qa-jobs", "maintenance-jobs",
           "consultancy-jobs"],
    "de": ["other-general-jobs", "sales-jobs", "healthcare-nursing-jobs", "manufacturing-jobs",
           "logistics-warehouse-jobs", "it-jobs", "graduate-jobs", "engineering-jobs",
           "hospitality-catering-jobs", "teaching-jobs", "consultancy-jobs", "accounting-finance-jobs",
           "pr-advertising-marketing-jobs", "hr-jobs", "retail-jobs", "trade-construction-jobs",
           "customer-services-jobs", "admin-jobs", "domestic-help-cleaning-jobs", "property-jobs",
           "social-work-jobs"],
}
ADZUNA_DAILY_BUDGET = 70       # max HTTP calls per day: 24 + 23 + 21 = 68, plus 2 for retries
ADZUNA_RESULTS_PER_PAGE = 50
ADZUNA_DELAY = 3               # seconds between calls

# --- LLM extraction (Ollama) ---
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen3.5:4b"
OLLAMA_NUM_CTX = 4096          # context size; the pipeline's test request uses it too, so the model is not reloaded
GOLD_LABELS_CSV = GOLD_DIR / "gold_labels.csv"

# --- trained models ---
CLASSIFIER_BUNDLE = MODEL_DIR / "job_text_classifiers.joblib"
TOOLS_RULE_ERRORS = MODEL_DIR / "tools_rule_errors.csv"
SALARY_MODEL = MODEL_DIR / "salary_bracket_model.joblib"
SALARY_PREDICTIONS = MODEL_DIR / "salary_bracket_predictions.csv"
SALARY_METRICS = MODEL_DIR / "salary_bracket_metrics.json"
