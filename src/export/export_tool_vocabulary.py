"""Export the tool dictionary (src/extraction/rules.py) for the Next.js app.

    python -m src.export.export_tool_vocabulary

Writes exports/tool_vocabulary.json and, if APP_DATA_DIR is set in the .env file,
<APP_DATA_DIR>/tool_vocabulary.json. The app uses it to read skills from CVs with the same
tool names and spellings as the job offers, so a CV's "Microsoft Excel" matches the offers' "Excel".

Shape: {"tools": [{"name": "Power BI", "caseSensitive": false}, ...], "aliases": {"powerbi": "Power BI", ...}}
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

import config
from src.extraction import rules

load_dotenv(config.ROOT / ".env")
EXPORT_FILE = config.ROOT / "exports" / "tool_vocabulary.json"


def main():
    names = {}
    for n in rules._CI:
        names.setdefault(rules.canonical_tool(n), False)
    for n in rules._CS:  # ambiguous with ordinary words ("Word", "Git"): must match case-sensitively
        names[rules.canonical_tool(n)] = True
    names.setdefault("Excel", False)
    vocab = {
        "tools": [{"name": n, "caseSensitive": cs} for n, cs in sorted(names.items(), key=lambda x: x[0].lower())],
        "aliases": dict(sorted(rules.ALIASES.items())),
    }

    targets = [EXPORT_FILE]
    if os.getenv("APP_DATA_DIR"):
        targets.append(Path(os.getenv("APP_DATA_DIR")) / "tool_vocabulary.json")
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False, indent=1)
        tmp.replace(target)
        print(f"Wrote {len(vocab['tools'])} tools and {len(vocab['aliases'])} aliases to {target}")


if __name__ == "__main__":
    main()
