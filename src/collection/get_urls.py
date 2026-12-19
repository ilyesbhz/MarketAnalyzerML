"""Read the public sitemap and persist the job URL history."""
import json
import re
from datetime import datetime, timezone

import requests

import config

URL_ENTRY = re.compile(r"<url>\s*<loc>(.*?)</loc>\s*<lastmod>(.*?)</lastmod>", re.S)


def fetch(url):
    r = requests.get(url, headers={"User-Agent": config.USER_AGENT}, timeout=60)
    r.raise_for_status()
    return r.text


def job_entries(url=config.SITEMAP_URL):
    """{job url: lastmod}. Since mid-December 2026 sitemap.xml is a sitemap INDEX: the job URLs moved to a
    sub-sitemap (sitemap_offres.xml), next to the companies', cities' and sectors' ones. Follow the index,
    reading only the job sub-sitemaps (all of them if none is named after jobs)."""
    text = fetch(url)
    if "<sitemapindex" in text:
        subs = re.findall(r"<sitemap>\s*<loc>(.*?)</loc>", text, re.S)
        subs = [s for s in subs if re.search(r"offre|job", s)] or subs
        entries = [e for s in subs for e in URL_ENTRY.findall(fetch(s))]
    else:
        entries = URL_ENTRY.findall(text)
    return {u: d for u, d in entries if "/job/" in u}


def main():
    config.INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).date().isoformat()
    current = job_entries()
    if not current:
        raise SystemExit("No job URLs found in the sitemap: not touching the saved list.")

    merged = {}
    if config.JOB_URLS.exists():
        with open(config.JOB_URLS, encoding="utf-8") as f:
            for j in json.load(f):
                day = j["lastmod"][:10]
                # entries saved before this feature: approximate with the sitemap's lastmod
                merged[j["url"]] = {"url": j["url"], "lastmod": j["lastmod"],
                                    "first_listed": j.get("first_listed") or day,
                                    "last_listed": j.get("last_listed") or day}
    before = len(merged)
    for url, lastmod in current.items():
        prev = merged.get(url)
        merged[url] = {"url": url, "lastmod": lastmod,
                       "first_listed": prev["first_listed"] if prev else today, "last_listed": today}

    with open(config.JOB_URLS, "w", encoding="utf-8") as f:
        json.dump(list(merged.values()), f, ensure_ascii=False, indent=1)

    gone = sum(1 for u in merged if u not in current)
    print(f"In sitemap now: {len(current)} | known before: {before} | new: {len(merged) - before} | "
          f"no longer listed: {gone} | total kept: {len(merged)}")
    print("Saved to", config.JOB_URLS)


if __name__ == "__main__":
    main()
