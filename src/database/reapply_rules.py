"""Re-apply the rule-based extraction (no language model, takes seconds) to every extracted job.

    python -m src.database.reapply_rules

Updates seniority, is_managerial, remote, tools and skills from the stored job texts using the
current rules (src/extraction/rules.py). Tools are replaced by the dictionary result (tools
from the language model are not used); skills only GROW (what the language model found is kept).
is_managerial is the language model's stored answer (seniority_llm = 'manager'), with the title rule
as the fallback when there is no usable answer (combine_managerial).
Safe to run as often as you like; the daily pipeline runs it after the extraction.
"""
from collections import Counter

from src.database import db
from src.database.runlog import pipeline_step
from src.extraction.rules import (combine_managerial, detect_methods, detect_remote, detect_tools,
                                  rule_seniority)

SELECT = """
SELECT e.job_pk, f.title, f.description, e.seniority, e.remote, e.tools, e.skills, e.is_managerial,
       e.seniority_llm, e.parse_failed
FROM core.job_extraction e JOIN core.fact_job f USING (job_pk)
"""
UPDATE = ("UPDATE core.job_extraction SET seniority = %s, is_managerial = %s, remote = %s, tools = %s, skills = %s "
          "WHERE job_pk = %s")


def union(old, new):
    out, seen = [], set()
    for x in list(old or []) + list(new or []):
        if x and x.lower() not in seen:
            seen.add(x.lower())
            out.append(x)
    return out


def main():
    with pipeline_step("apply_rules") as run:
        with db.connect() as conn:
            conn.execute("ALTER TABLE core.job_extraction ADD COLUMN IF NOT EXISTS is_managerial BOOLEAN")
            rows = conn.execute(SELECT).fetchall()
            run["rows_in"] = len(rows)
            before, after, changed, updates = Counter(), Counter(), 0, []
            managers, fallback = 0, 0
            for job_pk, title, description, sen, rem, tools, skills, mgr, sen_llm, parse_failed in rows:
                text = f"{title}\n{description or ''}"
                new_sen = rule_seniority(title, description)
                new_mgr = combine_managerial(title, sen_llm, parse_failed)
                managers += new_mgr
                fallback += sen_llm is None or bool(parse_failed)
                new_rem = detect_remote(text)
                new_tools = detect_tools(text)
                new_skills = union(skills, detect_methods(text))
                before[sen] += 1
                after[new_sen] += 1
                if (new_sen, new_mgr, new_rem, new_tools, new_skills) != (sen, mgr, rem, list(tools or []), list(skills or [])):
                    changed += 1
                    updates.append((new_sen, new_mgr, new_rem, new_tools, new_skills, job_pk))
            conn.cursor().executemany(UPDATE, updates)
            run["rows_out"] = changed
    print(f"Jobs checked: {len(rows)} | updated: {changed}")
    print("Seniority before:", dict(before.most_common()))
    print("Seniority after: ", dict(after.most_common()))
    print(f"Managers: {managers} (language model's answer; title rule used for {fallback} jobs without one)")


if __name__ == "__main__":
    main()
