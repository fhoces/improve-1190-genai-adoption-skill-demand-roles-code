"""From Lightcast postings to the firm-role-month table of Section 3 of the paper.

Steps (paper section in brackets):
  1. postings January 2022 to December 2024 of employers matched to US public firms (3.1; the match is an input);
  2. GenAI posting: its text holds a term of the printed dictionary (3.3);
  3. sample: firms with a GenAI posting from November 2022 on, and all their postings in the six-digit O*NET
     occupations of those GenAI postings (3.1);
  4. GenAI role: a role with a GenAI posting from November 2022 on, by any sample firm (3.3, 3.4);
  5. skills per posting: all, social and cognitive by the Lightcast names of Table B1 (3.2, Appendix B);
  6. intensity = 100 x category / all skills; counts = asinh(count); averaged by firm-role-month (3.2, Table 3 note);
     posting count of the cell kept as the weight (3.4).
"""
import os
import numpy as np
import pandas as pd

import paper_lists


def need(path):
    if not os.path.exists(path):
        raise SystemExit(f"STOP: input missing: {path}. See inputs/SOURCES.tsv for who holds it.")
    return path


def read_postings(path, cfg, firm_of, regex):
    c = cfg["columns"]
    keep_cols = [c["id"], c["date"], c["employer"], c["role"], c["onet"], c["text"]]
    parts = []
    for ch in pd.read_csv(path, usecols=keep_cols, dtype=str, chunksize=cfg["chunk_rows"], keep_default_na=False):
        ch["month"] = ch[c["date"]].str.slice(0, 7)
        ch = ch[(ch["month"] >= cfg["first_month"]) & (ch["month"] <= cfg["last_month"])]
        ch = ch.assign(firm=ch[c["employer"]].map(firm_of))
        ch = ch[ch["firm"].notna()]
        ch = ch.assign(genai=ch[c["text"]].str.contains(regex, na=False),
                       soc=ch[c["onet"]].str.slice(0, cfg["occupation_digits"]))
        parts.append(ch[[c["id"], "month", "firm", c["role"], "soc", "genai"]]
                     .rename(columns={c["id"]: "id", c["role"]: "role"}))
    p = pd.concat(parts, ignore_index=True)
    if p["id"].duplicated().any():
        raise SystemExit("STOP: posting ids are not unique.")
    return p


def skill_counts(path, cfg, ids, lists):
    c = cfg["columns"]
    soc_set = {s.lower() for s in lists["social"]}
    cog_set = {s.lower() for s in lists["cognitive"]}
    parts = []
    for ch in pd.read_csv(path, usecols=[c["id"], c["skill_name"]], dtype=str, chunksize=cfg["chunk_rows"],
                          keep_default_na=False):
        ch = ch[ch[c["id"]].isin(ids) & (ch[c["skill_name"]].str.strip() != "")]
        parts.append(pd.DataFrame({"id": ch[c["id"]].values,
                                   "skill": ch[c["skill_name"]].str.strip().str.lower().values}))
    s = pd.concat(parts, ignore_index=True)
    if cfg["dedupe_skills_within_posting"]:
        s = s.drop_duplicates(["id", "skill"])
    s["is_soc"] = s["skill"].isin(soc_set)
    s["is_cog"] = s["skill"].isin(cog_set)
    g = s.groupby("id").agg(n_all=("skill", "size"), n_soc=("is_soc", "sum"), n_cog=("is_cog", "sum"))
    return g


def build(inputs, cfg):
    f = cfg["files"]
    c = cfg["columns"]
    text = open(need(os.path.join(inputs, f["paper_text"])), encoding="utf-8").read()
    terms = paper_lists.genai_terms(text, cfg["paper_markers"])
    lists = paper_lists.table_b1(text, cfg["paper_markers"])
    if cfg["keyword_match"] == "whole_word":
        regex = paper_lists.genai_regex(terms)
    elif cfg["keyword_match"] == "substring":
        import re
        regex = re.compile("|".join(r"\s+".join(map(re.escape, t.split())) for t in terms), flags=re.IGNORECASE)
    else:
        raise SystemExit("STOP: keyword_match must be whole_word or substring.")

    m = pd.read_csv(need(os.path.join(inputs, f["firm_match"])), dtype=str, keep_default_na=False)
    m = m[m[c["firm_id"]].str.strip() != ""]
    if m[c["employer"]].duplicated().any():
        raise SystemExit("STOP: an employer name maps to more than one firm in the match file.")
    firm_of = dict(zip(m[c["employer"]], m[c["firm_id"]]))

    p = read_postings(need(os.path.join(inputs, f["postings"])), cfg, firm_of, regex)
    post = p["month"] >= cfg["post_from_month"]
    g_post = p[p["genai"] & post]
    firms = set(g_post["firm"])
    socs = set(g_post["soc"])
    s = p[p["firm"].isin(firms) & p["soc"].isin(socs)].copy()

    if cfg["treatment_level"] == "role":
        s["treated"] = s["role"].isin(set(g_post["role"])).astype(int)
        n_treated = g_post["role"].nunique()
    elif cfg["treatment_level"] == "firm_role":
        pairs = set(zip(g_post["firm"], g_post["role"]))
        s["treated"] = [int((a, b) in pairs) for a, b in zip(s["firm"], s["role"])]
        n_treated = len(pairs)
    else:
        raise SystemExit("STOP: treatment_level must be role or firm_role.")

    k = skill_counts(need(os.path.join(inputs, f["skills"])), cfg, set(s["id"]), lists)
    s = s.merge(k, how="left", left_on="id", right_index=True)
    for col in ("n_all", "n_soc", "n_cog"):
        s[col] = s[col].fillna(0)
    n_no_skill = int((s["n_all"] == 0).sum())
    n_postings_all = len(s)
    if cfg["no_skill_postings"] == "drop":
        s = s[s["n_all"] > 0].copy()
    elif cfg["no_skill_postings"] != "zero":
        raise SystemExit("STOP: no_skill_postings must be drop or zero.")
    den = s["n_all"].where(s["n_all"] > 0, np.nan)
    s["soc_int"] = (100 * s["n_soc"] / den).fillna(0.0)
    s["cog_int"] = (100 * s["n_cog"] / den).fillna(0.0)
    s["cog_cnt"] = np.arcsinh(s["n_cog"])
    s["soc_cnt"] = np.arcsinh(s["n_soc"])
    s["oth_cnt"] = np.arcsinh(s["n_all"] - s["n_soc"] - s["n_cog"])

    cells = (s.groupby(["firm", "role", "month"], as_index=False)
              .agg(cog_int=("cog_int", "mean"), soc_int=("soc_int", "mean"), cog_cnt=("cog_cnt", "mean"),
                   soc_cnt=("soc_cnt", "mean"), oth_cnt=("oth_cnt", "mean"), postings=("id", "size"),
                   treated=("treated", "max")))
    cells["post"] = (cells["month"] >= cfg["post_from_month"]).astype(int)
    cells["did"] = cells["treated"] * cells["post"]
    counts = {
        "genai_terms_read": len(terms), "social_skills_read": len(lists["social"]),
        "cognitive_skills_read": len(lists["cognitive"]),
        "genai_postings_from_post_month": len(g_post), "firms": len(firms), "occupations": len(socs),
        "postings_in_sample": n_postings_all, "postings_without_skills": n_no_skill,
        "postings_used": len(s), "roles": s["role"].nunique(), "genai_roles": int(n_treated),
        "cells": len(cells),
    }
    return cells, counts
