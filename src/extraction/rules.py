"""Rule-based extraction (no LLM): remote work, seniority evidence, named tools.

Rules decide where the text gives explicit evidence; the LLM only adds what the
rules cannot find (see llm_extract.py).
"""
import re
import unicodedata


def fold(s):
    """Lower-case and strip accents so patterns are simple."""
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


# ---------------------------------------------------------------- remote work
# Decided on the folded text (accents removed, lower case). Checked against 200 hand-labeled jobs:
#  - "sur site" alone is NOT used: it usually means field work ("depannage sur site chez le client")
#  - "hybride" alone is NOT used: "vehicule hybride", "environnements hybrides" are not a work mode
#  - "presentiel" / "base sur site" alone are the weakest onsite evidence: used only when nothing else is
#    found, and not next to a remote word or a task ("entretien presentiel ou telephonique")
#  - "en presentiel ou a distance" is hybrid only for teaching ("cours en ligne et en presentiel"); for
#    other jobs it describes a task ("rendez-vous en presentiel ou a distance")
#  - a work-mode word in the title ("... | Teletravail", "- Home Office") states the mode of the job
NO_REMOTE = re.compile(
    r"(pas de|sans|aucun|non|no|kein|ni)\W{0,3}(teletravail|remote|home ?office|travail a distance)|teletravail (non|impossible|exclu)")
MIXED = re.compile(
    r"hybrid\w*\s+in[- ]office|presentiel\s+\d\s+jours?|\d\s+(jours?|days?)\s*(/\s*\w+\s*)?(de |en |of )?(teletravail|remote)|"
    r"remote\s+\d\s+days?|presentiel\s+ou\s+hybride|partie du travail\s+(\w+\s+){0,4}a distance|"
    r"(cours|formations?|seances?)\s+(\w+\s+){0,4}((en\s+)?presentiel\s+(ou|et)\s+(en\s+)?(a distance|en ligne)|"
    r"(a distance|en ligne)\s+(ou|et)\s+(en\s+)?presentiel)")
ONSITE = re.compile(
    r"(100\s?%|full|entierement|uniquement|exclusivement)\W{0,3}(presentiel|sur site|vor ort|on[- ]?site)|\bvor ort\b|"
    r"presence (physique )?(sur site|obligatoire)|(poste|travail)\W{0,3}(sur site|en presentiel)|"
    r"on[- ]?site (position|role|only|job)|in[- ]office")
WEAK_ONSITE = re.compile(r"\bpresentiel\b|(base|exerce)e?\s+sur\s+site")
NEAR_REMOTE = re.compile(r"distan|en ligne|visio|telephon|hybrid|teletravail|remote|e-mail")
TASK_BEFORE = re.compile(r"(prospection|rendez-vous|entretiens?|prospects?)\W+(\S+\W+){0,6}$")
REMOTE = re.compile(
    r"(100\s?%|full|fully|entierement|totalement|complet)\W{0,3}(remote|teletravail|a distance)|full[- ]?remote|remote[- ]only|"
    r"work location:?\s*remote|\bremote (in|from) \w+|(poste|travail|equipe|emploi)s?\s+(\w+\s+){0,2}en\s+teletravail|"
    r"base[es]?\s+en\s+teletravail|travail\s+(\w+\s+)?a\s+distance|poste\s+(en\s+)?remote|"
    r"(lieu|location|localisation)\s*:\s*[^\n]{0,30}teletravail")
TITLE_REMOTE = re.compile(r"teletravail|home ?office|\bremote\b")
TITLE_PARTIAL = re.compile(r"partiel|hybrid|possible|\d\s*(jours?|days?)")
HYBRID = re.compile(
    r"teletravail (partiel|occasionnel|possible|ponctuel|selon|\d|hybride)|(possibilite|option|jours?|flexibilite|politique)\s+(de|d'|du|en)?\s*teletravail|"
    r"(travail|mode|modele|regime|format|organisation|poste|work(ing)?|schedule)\s+(en\s+|de\s+type\s+)?hybrid\w*|"
    r"hybrid\w*\s+(work|working|model|mode|arbeiten|office)|home ?office|teletravail")


def detect_remote(text):
    """Return 'remote', 'hybrid', 'onsite' or 'unspecified'. The first line of text is the title."""
    t = fold(text)
    title = t.split("\n", 1)[0]
    if NO_REMOTE.search(t):
        return "onsite"
    if MIXED.search(t):
        return "hybrid"
    if TITLE_REMOTE.search(title) and not TITLE_PARTIAL.search(title):
        return "remote"
    if ONSITE.search(t):
        return "onsite"
    if REMOTE.search(t):
        return "remote"
    if HYBRID.search(t):
        return "hybrid"
    for m in WEAK_ONSITE.finditer(t):
        if not (NEAR_REMOTE.search(t[max(0, m.start() - 40):m.end() + 40])
                or TASK_BEFORE.search(t[max(0, m.start() - 60):m.start()])):
            return "onsite"
    return "unspecified"


# ------------------------------------------------------------------ seniority
# Levels: intern / junior / mid / senior / unspecified, decided ONLY by explicit evidence:
#   - the words stage / PFE / alternance (title) -> intern
#   - the word "senior", or 5+ years of experience -> senior; 2 to 4 years -> mid
#   - the words junior / debutant / jeune diplome, or under 2 years -> junior
# "experimente", "confirme" and job names like "Responsable X" are NOT levels (checked against 200
# hand-labeled jobs): a manager title is reported separately by is_managerial().
INTERN_TITLE = re.compile(r"\b(stage|stagiaire|pfe|alternance|alternant|internship|intern)\b")
INTERN_TEXT = re.compile(r"\b(pfe|stage de fin d'etudes?)\b")
NOT_INTERN = re.compile(r"hors (stage|pfe|alternance)|sans (stage|alternance)")
SENIOR_TITLE = re.compile(r"\bsenior\b")
SENIOR_TEXT = re.compile(r"\b(profil|niveau|poste|role|level|profile)\s+(de\s+)?senior\b|\bsenior\s+(level|profile|profil|niveau)\b|"
                         r"\bprofil\s+(?:\w+\s+){1,2}senior\b|"                    # "profil operationnel senior"
                         r"(?:recherch\w*|recrut\w*)\s+(?:un|une|des)\s+(?:\S+\s+){1,4}seniors?\b")  # "recherche un directeur d'usine senior"
JUNIOR = re.compile(r"\b(debutant[es]*|jeunes? diplome[es]*|junior|sans experience|entry[- ]level|"
                    r"nouveaux? diplome[es]*|recently graduated|"
                    r"young graduate|fresh graduate|fraichement diplome[es]*)\b")
# "une premiere experience" is weak: it counts as junior only when no number of years is asked
JUNIOR_WEAK = re.compile(r"\b(premiere experience|first experience)\b")
# "beginners welcome / accepted / considered" opens the door to beginners but does not describe a junior post
BEGINNERS_OK = re.compile(r"(?:debutant\w*|jeunes? diplome\w*)[\s()es]*(?:\w+\s+){0,3}"
                          r"(?:accepte|bienvenu|encourage|welcome|etudie|considere)\w*|"
                          r"(?:accepte|ouvert|ouverte|accueill)\w*\s+(?:aux?\s+)?(?:les\s+)?(?:debutant|jeunes? diplome)\w*")
# "on ne recrute pas les debutants": a refused beginner is not a junior post
NO_BEGINNERS = re.compile(r"\b(?:ne|n')\s*(?:\w+\s+){0,2}pas\s+(?:de\s+|les\s+|des\s+)?debutant\w*|\bpas de debutant\w*")
# beginners AND experienced profiles both invited: no single level
BOTH_LEVELS = re.compile(r"debutant\w*\s+(?:\w+\s+){0,2}(?:ou|et)\s+(?:\w+\s+){0,3}(?:experimente|confirme|experience)\w*|"
                         # experienced CANDIDATES ("pour les profils experimentes"), not mentors ("accompagne par des
                         # profils experimentes")
                         r"\b(?:pour les|aux|recrut\w*|recherch\w*|accept\w*)\s+(?:des\s+|les\s+)?"
                         r"(?:profils?|candidats?|candidatures?)\s+(?:\w+\s+)?(?:experimente|confirme)\w*")
# years of experience: "3 ans", "2 a 5 ans", "2-5 years", "entre 0 et 3 ans", "up to 2 years", "plus de 5 ans".
# (?<!\d): a number never starts inside a longer one ("fort de plus de 100 ans" is not "00 ans" = 0 years)
YEARS_RANGE = re.compile(r"(?<!\d)(\d{1,2})\s*(?:-|to|a)\s*(\d{1,2})\s*\+?\s*(?:ans?|annees?|years?)\b|"
                         r"entre\s+(\d{1,2})\s+et\s+(\d{1,2})\s*(?:ans?|annees?|years?)\b")
YEARS_UPTO = re.compile(r"(?:jusqu'?a|up to|maximum|max\.?)\s*(\d{1,2})\s*(?:ans?|annees?|years?)\b")
YEARS_ONE = re.compile(r"(?<!\d)(\d{1,2})\s*\+?\s*(?:ans?|annees?|years?)\b")
EXP_CONTEXT = re.compile(r"exp|minimum|au moins|at least|\bmin\b|plus de|more than|profil|candidat")
MAX_YEARS = 20
# a person's age ("agee de 25 ans minimum", "aged 18 or over") is not experience either
NOT_EXPERIENCE = re.compile(r"existence|depuis|fonde|cree[e]? en|sur le marche|d'histoire|d'age|garantie|contrat|"
                            r"\bage[e]?s?\s+(?:de|d'au moins|entre|minimum|of)\b|\baged\b")
MANAGER_TITLE = re.compile(r"\b(responsables?|chefs?|directeurs?|directrices?|managers?|leads?|superviseu[rs]es?|"
                           r"head of|head|gerant[es]*)\b")
# job names that contain a management word but are not management
NOT_MANAGER = re.compile(r"\b(chef de (rang|partie)|community manager|account manager|social media manager)\b")


def is_managerial(title):
    """True when the job TITLE announces a management or head-of role (reported separately from seniority)."""
    t = fold(title)
    return bool(MANAGER_TITLE.search(t)) and not NOT_MANAGER.search(t)


def years_of_experience(text):
    """Lowest number of years the posting asks for (None if none is stated).
    A range gives its lower bound; 'up to N years' means beginners are fine (0).
    MAX_YEARS or more is a company's age ("plus de 40 ans de savoir-faire", "56 years of experience
    serving 22 countries"), not a requirement: Tanitjobs' own highest choice is "plus 10 ans"."""
    for m in YEARS_UPTO.finditer(text):
        return 0
    found = []
    for m in YEARS_RANGE.finditer(text):
        ctx = text[max(0, m.start() - 45): m.end() + 45]
        if NOT_EXPERIENCE.search(ctx) or not EXP_CONTEXT.search(ctx) or int(m.group(1) or m.group(3)) >= MAX_YEARS:
            continue
        found.append(int(m.group(1) or m.group(3)))
    if found:
        return found[0]
    for m in YEARS_ONE.finditer(text):
        ctx = text[max(0, m.start() - 45): m.end() + 45]
        before = text[max(0, m.start() - 14): m.start()]          # "junior a 3 ans": 3 is the TOP of a junior range
        if (NOT_EXPERIENCE.search(ctx) or not EXP_CONTEXT.search(ctx) or re.search(r"junior|debutant", before)
                or int(m.group(1)) >= MAX_YEARS):
            continue
        return int(m.group(1))
    return None


def rule_seniority(title, description):
    """intern / junior / mid / senior / unspecified, from explicit evidence only."""
    t, d = fold(title), fold(description)
    if INTERN_TITLE.search(t):
        return "intern"
    if INTERN_TEXT.search(d) and not NOT_INTERN.search(d):
        return "intern"
    senior_word = bool(SENIOR_TITLE.search(t) or SENIOR_TEXT.search(d))
    years = years_of_experience(t + "\n" + d)
    without_open_doors = NO_BEGINNERS.sub("", BEGINNERS_OK.sub("", t + "\n" + d))
    junior_word = bool(JUNIOR.search(without_open_doors)
                       or (years is None and JUNIOR_WEAK.search(without_open_doors)))
    if junior_word and (senior_word or (years is not None and years >= 2) or BOTH_LEVELS.search(t + "\n" + d)):
        return "unspecified"            # the posting asks for both beginners and experienced people
    if senior_word:
        return "senior"
    if junior_word:
        return "junior"
    if years is not None:
        return "junior" if years < 2 else "mid" if years < 5 else "senior"
    return "unspecified"


def combine_seniority(llm, rule):
    """Final seniority = the rule result.

    Measured on the development set: the LLM alone scored 78% against 100% for the rules,
    and a stricter prompt did not change that, because the model keeps guessing the level from
    the kind of job. The LLM's own answer is still stored (seniority_llm) for comparison."""
    return rule


# ---------------------------------------------------------------------- tools
# distinctive names: matched case-insensitively
_CI = [
    "Photoshop", "Illustrator", "InDesign", "Premiere Pro", "After Effects", "DaVinci Resolve", "Final Cut Pro",
    "CapCut", "Canva", "Figma", "Lightroom", "Blender", "AutoCAD", "SolidWorks", "CATIA", "Revit", "ArchiCAD",
    "SketchUp", "Lumion", "MS Project", "Microsoft Project", "Primavera", "ETABS", "Fusion 360", "ANSYS", "MATLAB",
    "Odoo", "Salesforce", "HubSpot", "Zoho", "Pipedrive", "QuickBooks", "Dynamics 365", "Navision", "Power BI",
    "Tableau", "Qlik", "Talend", "SSIS", "SSRS", "SQL Server", "MySQL", "PostgreSQL", "MongoDB", "Python",
    "JavaScript", "TypeScript", "React", "Angular", "Node.js", "PHP", "Laravel", "Spring Boot", "Docker",
    "Kubernetes", "Linux", "Windows Server", "Active Directory", "Azure", "AWS", "Airflow", "Spark", "Hadoop",
    "Kafka", "VBA", "Cisco", "Fortinet", "VMware", "GLPI", "Zabbix", "Selenium", "Jenkins", "Terraform",
    "Ansible", "Flutter", "WordPress", "Shopify", "WooCommerce", "Mailchimp", "Google Ads", "Meta Ads",
    "Facebook Ads", "Google Analytics", "SEMrush", "Hootsuite", "Google Workspace", "Microsoft 365",
    "Office 365", "Pack Office", "Microsoft Office", "PowerPoint", "Outlook", "Jira", "Trello", "Slack",
    "Notion", "SQL", "Java", ".NET", "C#", "C++", "Microsoft Access", "MS Access", "Microsoft Teams", "MS Word",
    "Microsoft Word", "MS Excel", "Microsoft Excel",
    "PowerBI", "Power Automate", "Power Apps", "SharePoint", "Looker", "Metabase", "BigQuery", "Redshift", "Databricks",
    "Snowflake", "dbt", "Delta Lake", "Microsoft Fabric", "Azure Synapse", "Synapse Analytics", "TimeXtender",
    "Informatica", "Fivetran", "Superset", "Grafana", "Prometheus", "Splunk", "Elasticsearch", "Kibana", "Redis",
    "RabbitMQ", "Postman", "GitHub", "GitLab",
    "Symfony", "Django", "Flask", "FastAPI", "Vue.js", "Next.js", "Spring", "PrestaShop", "Magento",
    "Apollo.io", "Lemlist", "Meta Business Suite", "Sales Navigator", "Zendesk", "Freshdesk", "ServiceNow", "Asana",
    "Monday.com", "Zoom", "Mailjet", "Brevo", "Sendinblue", "Semrush", "Ahrefs",
    "Lemlist", "Warmbly", "LinkedIn Campaign Manager", "Meta Ads Manager", "Search Console", "Google Search Console",
    "Google Sheets", "Miro", "Confluence", "Pennylane", "Winavocat", "Allplan", "Zend Framework", "Laminas",
    "Sage X3", "Sage 100", "Qualipro", "TUNEPS", "Tekla Structures", "Navisworks", "EPLAN", "Mastercam", "3ds Max",
    "V-Ray", "Autodesk Inventor", "DIALux", "Covadis", "Advance Design", "Autofluid", "Bluebeam Revu", "TopSolid",
    "QGIS", "nginx", "Nagios", "Veeam", "VMware ESXi", "Hyper-V", "OpenShift", "OVHcloud", "3CX", "GitLab CI",
    "GitHub Actions", "scikit-learn", "TensorFlow", "PyTorch", "NumPy", "pandas", "pytest", "Playwright", "Celery",
    "Django REST Framework", "ASP.NET Core", "React Native", "WinDev Mobile", "WebDev", "Drupal", "Supabase",
    "UiPath", "Power Query", "Looker Studio", "Google Analytics", "Google Drive", "VS Code", "Midjourney",
    "Adobe Firefly",
    "n8n", "Zapier", "OpenAI", "ChatGPT", "LangChain", "LangGraph", "LlamaIndex",
    "HTML", "CSS", "GraphQL", "NestJS", "Express.js", "ReactJS", "React.js", "Java EE", "JBoss", "Struts",
    "MariaDB", "T-SQL", "SSAS", "PySpark",
    "Google Cloud", "GCP", "Azure Data Factory", "Azure Data Lake Storage", "Azure DevOps",
    "Assyst CAD", "Orli", "Lectra", "Cisco Packet Tracer", "Solidity", "Ethereum", "Hyperledger Fabric",
]
# ambiguous with ordinary words: matched case-sensitively
_CS = ["Word", "Sage", "SAP", "Git", "Oracle", "Apache", "Gemini", "Workday", "Amadeus"]

ALIASES = {"powerbi": "Power BI", "synapse analytics": "Azure Synapse", "pack office": "Microsoft Office", "office 365": "Microsoft Office", "microsoft 365": "Microsoft Office",
           "ms project": "Microsoft Project", "ms access": "Microsoft Access", "ms word": "Word",
           "microsoft word": "Word", "ms excel": "Excel", "microsoft excel": "Excel",
           "meta ads manager": "Meta Ads", "facebook ads": "Meta Ads", "search console": "Google Search Console",
           "reactjs": "React", "react.js": "React", "gcp": "Google Cloud", "google cloud platform": "Google Cloud",
           "adobe premiere": "Premiere Pro", "premiere": "Premiere Pro", "autocad": "AutoCAD",
           "hubspot crm": "HubSpot", "crm odoo": "Odoo", "postgresql": "PostgreSQL", "ga4": "Google Analytics",
           "google analytics 4": "Google Analytics", "semrush": "SEMrush", "struts": "Struts",
           "java ee": "Java EE", "spark / pyspark": "PySpark", "apache spark": "Spark"}


def _pat(name, flags):
    return re.compile(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", flags)


_B, _E = r"(?<![A-Za-z0-9_])", r"(?![A-Za-z0-9_])"
_TOOL_PATTERNS = ([(n, _pat(n, re.I)) for n in _CI] + [(n, _pat(n, 0)) for n in _CS]
                  + [("Excel", re.compile(_B + r"[Ee]xcel" + _E + r"(?!\s+(?:at|in|as|on)\b)")),
                     ("Adobe Premiere", re.compile(_B + r"Adobe Premiere" + _E)),
                     # bare "Premiere" only inside a tool list ("Photoshop/Premiere"), not French "première"
                     ("Premiere", re.compile(r"(?:(?<=,\s)|(?<=,)|(?<=\()|(?<=/\s)|(?<=/))Premiere" + _E)),
                     # lower-case "word" only next to excel/powerpoint ("word, excel")
                     ("Word", re.compile(r"(?i)" + _B + r"word(?=\s*(?:,|/|et|and)\s*(?:excel|powerpoint))"
                                         r"|(?<=excel, )word|(?<=excel et )word|(?<=excel/)word")),
                     # "Claude" the AI model, not a person ("Rue Claude Bernard")
                     ("Claude", re.compile(_B + r"Claude" + _E + r"(?!\s+[A-Z][a-z])")),
                     # "Make" the automation platform only inside a tool list ("n8n, Make, Zapier")
                     ("Make", re.compile(r"(?:(?<=,\s)|(?<=,)|(?<=\()|(?<=/\s)|(?<=/))Make"
                                         r"(?=\s*[,)/.]|\s+(?:ou|or|et|and)\s)"))])

# every name the dictionary knows, lower-cased -> canonical display name
_CANONICAL = {n.lower(): ALIASES.get(n.lower(), n)
              for n in _CI + _CS + ["Excel", "Claude", "Make", "Premiere Pro"]}
_CANONICAL.update(ALIASES)


def canonical_tool(name):
    """One spelling per tool ('Microsoft Excel', 'excel' -> 'Excel'). Unknown names come back stripped."""
    name = (name or "").strip()
    return _CANONICAL.get(name.lower(), name)


def detect_tools(text):
    """Named tools found in the text, in order of appearance.

    A match that sits inside a longer match is dropped, so 'Azure Data Factory' does not
    also produce 'Azure'."""
    text = text or ""
    spans = []                                    # (start, end, canonical name)
    for name, pat in _TOOL_PATTERNS:
        canon = canonical_tool(name)
        spans += [(m.start(), m.end(), canon) for m in pat.finditer(text)]
    kept = [s for s in spans
            if not any(o[0] <= s[0] and s[1] <= o[1] and (o[1] - o[0]) > (s[1] - s[0])
                       and o[2] != s[2] for o in spans)]
    out, seen = [], set()
    for _, _, name in sorted(kept):
        if name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out


# -------------------------------------------------------------------- methods
# Methods, standards and practices that job seekers look for but that are not software.
_METHODS_CI = ["HACCP", "ISO 9001", "ISO 14001", "ISO 45001", "ISO 22000", "ISO 27001", "ISO 13485", "Lean Manufacturing", "Lean",
               "Six Sigma", "Kaizen", "Agile", "Scrum", "Kanban", "ITIL", "BPMN", "CI/CD", "DevOps", "AMDEC", "FMEA", "PDCA",
               "BPF", "ISO 17025", "Data Warehouse", "Data Lake", "Data Modeling", "Data Modelling", "ETL", "ELT"]
_METHODS_CS = ["5S", "SMED", "TPM", "GMP", "PMP", "UML", "KPI"]
_METHOD_PATTERNS = ([(n, _pat(n, re.I)) for n in _METHODS_CI] + [(n, _pat(n, 0)) for n in _METHODS_CS])


def detect_methods(text):
    """Named methods / standards found in the text, in order of appearance (not software)."""
    text = text or ""
    found = []
    for name, pat in _METHOD_PATTERNS:
        m = pat.search(text)
        if m:
            found.append((m.start(), name))
    out, seen = [], set()
    for _, name in sorted(found):
        if name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out
