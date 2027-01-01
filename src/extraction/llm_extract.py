"""Extract seniority, tools, and skills with Ollama and deterministic rules.

Seniority and tools stored by the pipeline come from the rules: on the fresh test set the LLMs
tried (qwen2.5:7b, qwen3.5:4b, qwen3.5:9b) scored 0.67-0.71 seniority accuracy against 0.88 for
the rules, and adding qwen2.5's tools lowered precision from 0.77 to 0.65 (company names,
standards, methods). Their answers are kept as seniority_llm / tools_llm for comparison; the
skills come from the LLM. qwen3.5:4b is used: best of the three and fastest on a 6 GB GPU
(see src.evaluation.compare_llms).
"""
import argparse
import json
import statistics

import re
import time

import pandas as pd
import requests

import config
from src.evaluation.score_gold import load_gold, predictions_path
from src.extraction.rules import (combine_seniority, detect_remote, detect_tools,
                                  rule_seniority)

SENIORITY = ["intern", "junior", "mid", "senior", "manager", "unspecified"]
MAX_CHARS = 3500          # description is cut here to keep the prompt small
FULL_RUN_JOBS = 3128      # usable Tanitjobs jobs, for the time estimate

SCHEMA = {
    "type": "object",
    "properties": {
        "seniority": {"type": "string", "enum": SENIORITY},
        "tools": {"type": "array", "items": {"type": "string"}},
        "skills": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["seniority", "tools", "skills"],
}

SYSTEM_PROMPT = """You extract structured data from ONE job posting (French, English or Arabic).
Answer only with JSON. Use only what the text says; never guess.

seniority: exactly one of intern, junior, mid, senior, manager, unspecified.
Decide ONLY from level words or years of experience written in the posting or its title.
The kind of job does NOT tell the level: assistant, aide, conseiller, technicien, vendeur are NOT junior by themselves.
- intern: stage, PFE, alternance, internship.
- junior: debutant, jeune diplome, entry level, or LESS than 2 years of experience.
- mid: 2 to under 5 years of experience ("2 ans minimum" is mid), with no senior or manager wording.
- senior: "senior", "confirme", "experimente", or 5 or more years.
- manager: responsable, chef de, lead, directeur, superviseur, manager. This wins over senior.
- unspecified: no level word and no number of years. This is the most common answer.

tools: names of SOFTWARE or SYSTEMS written in the text (for example Excel, SAP, Photoshop, AutoCAD). Not machines, not tasks, not skills.
Never list generic categories or phrases: software, hardware, ERP, CRM, "outils bureautiques", "internal software".
Empty list if none.

skills: up to 8 short skills the job requires (2-4 words, lowercase, same language as the posting).
Empty list if none."""

def clean_list(items, max_items, max_len=60):
    out, seen = [], set()
    for x in items or []:
        if not isinstance(x, str):
            continue
        x = " ".join(x.split()).strip(" .,;:-")
        if not x or len(x) > max_len or x.lower() in seen:
            continue
        seen.add(x.lower())
        out.append(x)
        if len(out) >= max_items:
            break
    return out


def parse_answer(text):
    """JSON text from the model -> clean dict, or None if unusable."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    sen = str(data.get("seniority", "")).strip().lower()
    if sen not in SENIORITY:
        sen = "unspecified"
    return {"seniority": sen,
            "tools": clean_list(data.get("tools"), 15),
            "skills": clean_list(data.get("skills"), 8)}


def ask(title, description, model=None, base_url=None):
    """One Ollama call. Returns (result dict or None, stats dict)."""
    base_url = base_url or config.OLLAMA_URL
    model = model or config.OLLAMA_MODEL
    body = {
        "model": model, "stream": False, "keep_alive": "30m",
        "format": SCHEMA, "options": {"temperature": 0, "num_ctx": config.OLLAMA_NUM_CTX},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Title: {title}\n\nDescription:\n{(description or '')[:MAX_CHARS]}"},
        ],
    }
    if model.startswith("qwen3"):        # reasoning models: answer directly, no thinking step
        body["think"] = False
    r = requests.post(f"{base_url}/api/chat", json=body, timeout=300)
    if r.status_code == 400:           # older Ollama without JSON-schema support
        body["format"] = "json"
        r = requests.post(f"{base_url}/api/chat", json=body, timeout=300)
    r.raise_for_status()
    data = r.json()
    ev = data.get("eval_duration") or 0
    stats = {
        "seconds": (data.get("total_duration") or 0) / 1e9,
        "prompt_tokens": data.get("prompt_eval_count"),
        "output_tokens": data.get("eval_count"),
        "tokens_per_s": (data.get("eval_count") or 0) / (ev / 1e9) if ev else None,
    }
    return parse_answer((data.get("message") or {}).get("content")), stats


def extract_job(title, description, **kw):
    """Full extraction for one job: LLM + rules, combined.
    Returns (result, stats, parse_failed)."""
    result, stats = ask(title, description, **kw)
    failed = result is None
    if failed:                          # one retry, then fall back to empty values
        result, stats2 = ask(title, description, **kw)
        stats["seconds"] += stats2["seconds"]
        failed = result is None
    result = result or {"seniority": "unspecified", "tools": [], "skills": []}
    text = f"{title}\n{description or ''}"
    rule_sen = rule_seniority(title, description)
    rule_tools = detect_tools(text)
    out = {
        "seniority_llm": result["seniority"],
        "seniority_rules": rule_sen,
        "seniority": combine_seniority(result["seniority"], rule_sen),
        "tools_llm": result["tools"],
        "tools_rules": rule_tools,
        "tools": rule_tools,
        "skills": result["skills"],
        "remote": detect_remote(text),
    }
    return out, stats, failed


def extract_with_retry(title, description, model, tries=3):
    """Ollama sometimes answers one call with a 500 error and recovers after a pause."""
    for attempt in range(1, tries + 1):
        try:
            return extract_job(title, description, model=model)
        except (requests.HTTPError, requests.Timeout) as e:
            if attempt == tries:
                raise
            print(f"  Ollama error ({type(e).__name__}), retrying in {15 * attempt} s ({attempt}/{tries})...")
            time.sleep(15 * attempt)


def run_gold(limit=None, prefix="gold", model=None):
    """Run the LLM on a labeled sample. Another model than the default writes its own file
    (<prefix>_predictions_<model>.csv), so models can be compared on the same jobs.
    Progress is saved every 25 jobs; a run that stopped resumes where it left off."""
    model = model or config.OLLAMA_MODEL
    gold, src = load_gold(prefix)
    jobs = pd.read_csv(config.JOBS_CLEAN_CSV, dtype={"job_id": str},
                       usecols=["job_id", "title", "description"])
    df = gold[["job_id"]].merge(jobs, on="job_id", how="left")
    if limit:
        df = df.head(limit)
    config.EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    out = predictions_path(prefix)
    if model != config.OLLAMA_MODEL:
        out = out.with_name(f"{out.stem}_{re.sub(r'[^A-Za-z0-9.]+', '-', model)}.csv")
    partial = out.with_suffix(".partial.csv")
    rows = pd.read_csv(partial, dtype=str).to_dict("records") if partial.exists() else []
    done = {r["job_id"] for r in rows}
    print(f"Set: {prefix} | model: {model} | jobs: {len(df)} | labels: {src}"
          + (f" | resuming: {len(done)} already done" if done else "") + "\n")

    secs = []
    for i, r in enumerate(df.itertuples(), 1):
        if r.job_id in done:
            continue
        result, st, failed = extract_with_retry(r.title, r.description, model)
        secs.append(st["seconds"])
        tps = f"{st['tokens_per_s']:.0f} tok/s" if st["tokens_per_s"] else "?"
        print(f"[{i}/{len(df)}] {st['seconds']:5.1f}s | {result['seniority']:<11} (llm {result['seniority_llm']}, rules {result['seniority_rules']}) | "
              f"tools: {', '.join(result['tools']) or '-'} | {st['prompt_tokens']} in, "
              f"{st['output_tokens']} out, {tps}{' | PARSE FAILED' if failed else ''}")
        rows.append({"job_id": r.job_id, "title": r.title,
                     "seniority_llm": result["seniority_llm"], "seniority_rules": result["seniority_rules"],
                     "seniority_pred": result["seniority"],
                     "tools_llm": "|".join(result["tools_llm"]), "tools_rules": "|".join(result["tools_rules"]),
                     "tools_pred": "|".join(result["tools"]), "skills_pred": "|".join(result["skills"]),
                     "remote_pred": result["remote"], "parse_failed": failed,
                     "seconds": round(st["seconds"], 2), "prompt_tokens": st["prompt_tokens"],
                     "output_tokens": st["output_tokens"], "model": model})
        if len(rows) % 25 == 0:
            pd.DataFrame(rows).to_csv(partial, index=False, encoding="utf-8-sig")

    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    partial.unlink(missing_ok=True)
    print(f"\nSaved {len(rows)} predictions to {out}")
    if secs:
        steady = secs[1:] or secs           # the first call also loads the model
        avg = statistics.mean(steady)
        print(f"First call (includes model loading): {secs[0]:.1f}s")
        print(f"Average per job afterwards: {avg:.1f}s (median {statistics.median(steady):.1f}s)")
        print(f"Estimated time for {FULL_RUN_JOBS} jobs: {avg * FULL_RUN_JOBS / 3600:.1f} hours")
    print(f"Parse failures: {sum(str(r['parse_failed']) == 'True' for r in rows)}")
    print(f"\nNext: python -m src.evaluation.score_gold --set {prefix}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gold", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--set", default="gold", choices=["gold", "test", "fresh", "level", "level2", "level3"])
    ap.add_argument("--model", default=None, help=f"Ollama model to use (default {config.OLLAMA_MODEL})")
    args = ap.parse_args()
    try:
        if args.check:
            result, st = ask("Responsable comptable", "Maitrise de SAP et Excel. 5 ans d'experience.", model=args.model)
            print("Ollama answered in", round(st["seconds"], 1), "s ->", result)
        elif args.gold:
            run_gold(args.limit, args.set, args.model)
        else:
            ap.print_help()
    except requests.ConnectionError:
        raise SystemExit(f"Cannot reach Ollama at {config.OLLAMA_URL}. Is the Ollama app running?")
    except requests.HTTPError as e:
        raise SystemExit(f"Ollama error: {e}. If the model is missing run: ollama pull {config.OLLAMA_MODEL}")


if __name__ == "__main__":
    main()
