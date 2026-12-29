"""Write made-up files shaped like the Lightcast postings the paper describes. They are NOT the authors' data.

    python3 test/make_fake.py <paper text> <out folder> [--seed 1190] [--scale 1.0]

Writes <out>/postings.csv (ID, POSTED, COMPANY_NAME, TITLE, TITLE_NAME, ONET, ONET_NAME, BODY), <out>/posting_skills.csv
(ID, SKILL, SKILL_NAME, one row per posting and skill, sorted by ID, a few repeated rows, postings without skills have
no row), <out>/employer_to_public_firm.csv (COMPANY_NAME, FIRM_ID; some blanks and unused rows), a copy of the paper text,
and <out>/truth.json: what the generator WROTE (which postings got a GenAI term, by which matched firm), never a target.

Shape: months December 2021 to January 2025 (the two outer months must be dropped); public firms that adopt, public firms that
never mention GenAI, private employers that do (and must be left out); occupations with and without GenAI postings; roles that
mention a GenAI term only before November 2022 (must stay controls); near-miss words; blank texts; postings without skills.
The term list and the Table B1 skill names are read from the paper text, as in the chain.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import paper_lists  # noqa: E402

FILLER = ["Join our team to support daily operations.", "You will work with stakeholders across the business.",
          "Bachelor's degree or equivalent experience required.", "We offer competitive pay and benefits.",
          "Responsibilities include reporting, planning and quality checks.", "Experience with Excel preferred.",
          "Travel up to 10 percent.", "Equal opportunity employer."]
NEAR_MISS = ["experience with machine learning", "artificial intelligence initiatives", "grokking complex systems",
             "use of Copilot is a plus", "familiar with LLMs", "prompt engineering exposure", "NLP pipelines"]
OTHER_SKILLS = ["SQL (Programming Language)", "Microsoft Excel", "Customer Service", "Project Management", "Python",
                "Sales", "Scheduling", "Accounting", "Auditing", "Budgeting", "Inventory Management", "Java",
                "Marketing", "Cash Handling", "Data Entry", "Forklift Truck", "Merchandising", "Nursing",
                "Quality Assurance", "Risk Analysis", "Salesforce", "Tableau", "Warehousing", "Workflow Management",
                "Purchasing", "Payroll", "Agile Methodology", "Cloud Computing", "Recruitment", "Onboarding"]


def hexid(rng, prefix, n):
    return [prefix + "".join(rng.choice(list("0123456789ABCDEF"), 16)) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paper")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=1190)
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "settings.json")))
    text = open(a.paper, encoding="utf-8").read()
    terms = paper_lists.genai_terms(text, cfg["paper_markers"])
    b1 = paper_lists.table_b1(text, cfg["paper_markers"])
    os.makedirs(a.out, exist_ok=True)

    months = pd.period_range("2021-12", "2025-01", freq="M")
    post_from = pd.Period("2022-11", "M")
    # occupations: 40, the first 25 can hold GenAI roles
    majors = [11, 13, 15, 27, 41, 43, 29, 53]
    socs = sorted({f"{rng.choice(majors)}-{rng.integers(1000, 9999):04d}" for _ in range(60)})[:40]
    rng.shuffle(socs)
    gen_socs = set(socs[:25])
    roles = []
    for s in socs:
        for rid in hexid(rng, "ET", int(rng.integers(6, 14))):
            roles.append({"TITLE": rid, "TITLE_NAME": f"Role {len(roles) + 1}", "soc": s})
    roles = pd.DataFrame(roles)
    in_gen = roles["soc"].isin(gen_socs).values
    roles["treated_kind"] = np.where(in_gen & (rng.random(len(roles)) < 0.25), "adopt",
                                     np.where(in_gen & (rng.random(len(roles)) < 0.12), "pre_only", "none"))
    roles["p_soc"] = rng.beta(2, 25, len(roles))
    roles["p_cog"] = rng.beta(2, 30, len(roles))

    # employers: 35 adopting public firms, 10 public firms that never adopt, 15 private employers
    kinds = ["adopt"] * 35 + ["public_never"] * 10 + ["private"] * 15
    emps = pd.DataFrame({"COMPANY_NAME": [f"Company {i:03d} {rng.choice(['Inc.', 'Corp.', 'LLC', 'Holdings'])}"
                                          for i in range(len(kinds))], "kind": kinds})
    emps["FIRM_ID"] = [f"PF{i:05d}" if k != "private" else "" for i, k in enumerate(kinds)]

    all_names = b1["social"] + b1["cognitive"] + OTHER_SKILLS
    skill_id = dict(zip(all_names, hexid(rng, "KS", len(all_names))))

    rows, skill_rows, wrote = [], [], []
    pid = 0
    for _, e in emps.iterrows():
        pick = rng.choice(len(roles), size=int(rng.integers(25, 55)), replace=False)
        for ri in pick:
            r = roles.iloc[ri]
            lam = float(np.exp(rng.normal(-0.2, 1.0))) * a.scale
            size_effect = 0.6 + 0.5 * np.log1p(lam)          # bigger firm-role cells get a bigger shift
            for m in months:
                for _ in range(rng.poisson(lam)):
                    pid += 1
                    day = int(rng.integers(1, 29))
                    post = m >= post_from
                    body = " ".join(rng.choice(FILLER, 3))
                    term = None
                    if r["treated_kind"] == "adopt" and post and e["kind"] in ("adopt", "private") and rng.random() < 0.2:
                        term = str(rng.choice(terms))
                    elif r["treated_kind"] == "pre_only" and not post and e["kind"] == "adopt" and rng.random() < 0.3:
                        term = str(rng.choice(terms))
                    if term is not None:
                        shown = term.upper() if rng.random() < 0.2 else term
                        if " " in shown and rng.random() < 0.3:
                            shown = shown.replace(" ", "\n", 1)
                        body = body + f" Experience with {shown} tools." + " " + str(rng.choice(FILLER))
                    elif rng.random() < 0.05:
                        body = body + " " + str(rng.choice(NEAR_MISS)) + "."
                    if rng.random() < 0.01:
                        body = ""
                    ID = f"{pid:012d}"
                    rows.append((ID, f"{m.year}-{m.month:02d}-{day:02d}", e["COMPANY_NAME"], r["TITLE"],
                                 r["TITLE_NAME"], r["soc"] + ".00", f"Occupation {r['soc']}", body))
                    if term is not None and body:
                        wrote.append((ID, str(m), e["kind"], e["FIRM_ID"], r["TITLE"], r["soc"]))
                    if rng.random() < 0.04:
                        continue  # no skills tagged
                    shift = r["treated_kind"] == "adopt" and post
                    n = 1 + rng.poisson(10)
                    n_other_extra = rng.poisson(1.5 * size_effect) if shift else 0
                    u = rng.random(n)
                    names = []
                    for x in u:
                        if x < r["p_soc"]:
                            names.append(str(rng.choice(b1["social"])))
                        elif x < r["p_soc"] + r["p_cog"]:
                            names.append(str(rng.choice(b1["cognitive"])))
                        else:
                            names.append(str(rng.choice(OTHER_SKILLS)))
                    names += [str(rng.choice(OTHER_SKILLS)) for _ in range(n_other_extra)]
                    if rng.random() < 0.03:
                        names.append(names[0])  # a repeated tag
                    for nm in names:
                        skill_rows.append((ID, skill_id[nm], nm))

    post_df = pd.DataFrame(rows, columns=["ID", "POSTED", "COMPANY_NAME", "TITLE", "TITLE_NAME", "ONET", "ONET_NAME", "BODY"])
    post_df["_m"] = post_df["POSTED"].str.slice(0, 7)
    post_df = post_df.sample(frac=1, random_state=a.seed).sort_values("_m", kind="stable").drop(columns="_m")
    post_df.to_csv(os.path.join(a.out, "postings.csv"), index=False)
    sk = pd.DataFrame(skill_rows, columns=["ID", "SKILL", "SKILL_NAME"]).sort_values("ID", kind="stable")
    sk.to_csv(os.path.join(a.out, "posting_skills.csv"), index=False)
    match = emps.loc[emps["kind"] != "private", ["COMPANY_NAME", "FIRM_ID"]]
    extra = pd.DataFrame({"COMPANY_NAME": ["Unrelated Listed Co", "Another Listed Co", "Blank Id Co"],
                          "FIRM_ID": ["PF90001", "PF90002", ""]})
    pd.concat([match, extra]).to_csv(os.path.join(a.out, "employer_to_public_firm.csv"), index=False)
    shutil.copy(a.paper, os.path.join(a.out, cfg["files"]["paper_text"]))

    w = pd.DataFrame(wrote, columns=["ID", "month", "kind", "FIRM_ID", "TITLE", "soc"])
    w = w[(w["month"] >= "2022-11") & (w["month"] <= "2024-12") & (w["kind"] == "adopt")]
    truth = {"note": "what the generator wrote into the texts; not a target of the paper",
             "genai_postings_from_post_month": int(len(w)), "firms": int(w["FIRM_ID"].nunique()),
             "occupations": int(w["soc"].nunique()), "genai_roles": int(w["TITLE"].nunique()),
             "postings_written": int(len(post_df)), "skill_rows": int(len(sk))}
    json.dump(truth, open(os.path.join(a.out, "truth.json"), "w"), indent=1)
    print(json.dumps(truth))


if __name__ == "__main__":
    main()
