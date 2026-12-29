"""An independent short re-computation of Table 3, model by model, from the same made-up files.

Written apart from code/: plain csv reading, its own text matching, cells kept in dictionaries, and the regression
as one big weighted least-squares problem with every fixed effect as a sparse dummy column (no demeaning).
It reads the two printed lists through code/paper_lists.py only (they are tested on their own in test_all.py).
"""
import csv
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import paper_lists  # noqa: E402

MARKERS = {"dict_start": "Our dictionary comprises three types of terms", "dict_end": "We deliberately restrict",
           "b1_start": "Table B1. Lightcast skills", "b1_end": "Note: The keywords in Bold"}


def has_term(body, pats):
    t = " ".join(body.lower().split())
    return any(p.search(t) for p in pats)


def run(folder):
    text = open(os.path.join(folder, "paper-v3.txt"), encoding="utf-8").read()
    terms = [t.lower() for t in paper_lists.genai_terms(text, MARKERS)]
    b1 = paper_lists.table_b1(text, MARKERS)
    soc_names = {x.lower() for x in b1["social"]}
    cog_names = {x.lower() for x in b1["cognitive"]}
    pats = [re.compile(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])") for t in terms]

    firm = {}
    with open(os.path.join(folder, "employer_to_public_firm.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            if r["FIRM_ID"].strip():
                firm[r["COMPANY_NAME"]] = r["FIRM_ID"]
    posts = {}
    with open(os.path.join(folder, "postings.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            m = r["POSTED"][:7]
            if not ("2022-01" <= m <= "2024-12") or r["COMPANY_NAME"] not in firm:
                continue
            posts[r["ID"]] = (firm[r["COMPANY_NAME"]], r["TITLE"], m, r["ONET"][:7], has_term(r["BODY"], pats))
    gen = [v for v in posts.values() if v[4] and v[2] >= "2022-11"]
    firms = {v[0] for v in gen}
    occs = {v[3] for v in gen}
    troles = {v[1] for v in gen}
    sample = {k: v for k, v in posts.items() if v[0] in firms and v[3] in occs}

    seen = defaultdict(set)
    with open(os.path.join(folder, "posting_skills.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            if r["ID"] in sample and r["SKILL_NAME"].strip():
                seen[r["ID"]].add(r["SKILL_NAME"].strip().lower())
    acc = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0, 0.0])
    for k, (f, role, m, occ, _) in sample.items():
        sk = seen.get(k)
        if not sk:
            continue
        ns = sum(s in soc_names for s in sk)
        nc = sum(s in cog_names for s in sk)
        n = len(sk)
        a = acc[(f, role, m)]
        a[0] += 1
        a[1] += 100.0 * nc / n
        a[2] += 100.0 * ns / n
        a[3] += math.asinh(nc)
        a[4] += math.asinh(ns)
        a[5] += math.asinh(n - ns - nc)
    keys = sorted(acc)
    cnt = np.array([acc[k][0] for k in keys], float)
    Y = np.array([[acc[k][j] / acc[k][0] for j in range(1, 6)] for k in keys])
    did = np.array([float(k[1] in troles and k[2] >= "2022-11") for k in keys])
    fr_ix = {}
    mo_ix = {}
    fr = np.array([fr_ix.setdefault((k[0], k[1]), len(fr_ix)) for k in keys])
    mo = np.array([mo_ix.setdefault(k[2], len(mo_ix)) for k in keys])
    n = len(keys)
    # columns: did, firm-role dummies, month dummies except the first month seen
    rows = np.concatenate([np.arange(n), np.arange(n), np.arange(n)[mo > 0]])
    cols = np.concatenate([np.zeros(n, int), 1 + fr, 1 + len(fr_ix) + mo[mo > 0] - 1])
    vals = np.ones(len(rows))
    vals[:n] = did
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n, 1 + len(fr_ix) + len(mo_ix) - 1))
    sw = np.sqrt(cnt)
    Xw = sparse.diags(sw) @ X
    betas = []
    for j in range(5):
        sol = lsqr(Xw, sw * Y[:, j], atol=1e-15, btol=1e-15, iter_lim=200000)[0]
        betas.append(float(sol[0]))
    return {"beta": betas, "mean": [float(x) for x in Y.mean(axis=0)], "N": n, "firms": len(firms),
            "occupations": len(occs), "genai_roles": len(troles), "genai_postings": len(gen)}


if __name__ == "__main__":
    print(run(sys.argv[1]))
