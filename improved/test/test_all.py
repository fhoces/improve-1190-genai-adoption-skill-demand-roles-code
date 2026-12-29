"""All checks of the chain, on made-up files. Exit code 1 when any check fails.

    python3 test/test_all.py [--code <code folder>] [--data <made-up folder>] [--out <checks file>]

The made-up folder is written by test/make_fake.py (it is made when missing). Nothing here is a target of the paper:
the checks compare the chain with what the generator wrote, with an independent re-computation (test/oracle.py), and the
estimator with a dense dummy-variable regression.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oracle  # noqa: E402


def dense_check(code):
    """The estimator against a dense regression with every dummy, and two-way clustered errors written out by hand."""
    sys.path.insert(0, code)
    import importlib
    hdfe = importlib.import_module("hdfe")
    rng = np.random.default_rng(7)
    n = 600
    firm = rng.integers(0, 12, n)
    role = rng.integers(0, 15, n)
    fr = firm * 100 + role
    month = rng.integers(0, 10, n)
    did = ((role < 5) & (month >= 4)).astype(float)
    w = rng.integers(1, 30, n).astype(float)
    y = 0.3 * did + rng.normal(0, 1, n) + 0.1 * month + (fr % 7) * 0.2
    r = hdfe.fit(y, did[:, None], w, [fr, month], [firm, role], ["did"], small_sample=True)
    _, fri = np.unique(fr, return_inverse=True)
    D = np.column_stack([did, np.eye(fri.max() + 1)[fri], np.eye(10)[month][:, 1:]])
    sw = np.sqrt(w)
    b, *_ = np.linalg.lstsq(D * sw[:, None], y * sw, rcond=None)
    e = y - D @ b
    # two-way clustered variance of the did coefficient, with the partialled regressor
    Q = D[:, 1:]
    xt = did - Q @ np.linalg.lstsq(Q * sw[:, None], did * sw, rcond=None)[0]
    bread = 1.0 / np.sum(w * xt * xt)
    N = n
    K = 1 + (fri.max() + 1) + 10 - 1
    V = 0.0
    for sign, cl in ((1, firm), (1, role), (-1, firm * 1000 + role)):
        G = len(np.unique(cl))
        s = pd.Series(w * xt * e).groupby(cl).sum().values
        V += sign * G / (G - 1) * (N - 1) / (N - K) * bread * np.sum(s * s) * bread
    return [("estimator: beta equals the dense dummy regression", r["beta"][0], b[0], abs(r["beta"][0] - b[0]) < 1e-8),
            ("estimator: two-way clustered SE equals the hand-written formula", r["se"][0], float(np.sqrt(V)),
             abs(r["se"][0] - np.sqrt(V)) < 1e-8)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=os.path.join(HERE, "..", "code"))
    ap.add_argument("--data", default=os.path.join(HERE, "fake"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    code = os.path.abspath(a.code)
    paper = os.path.join(HERE, "..", "inputs", "paper-v3.txt")
    if not os.path.exists(os.path.join(a.data, "paper-v3.txt")) and not os.path.exists(paper):
        raise SystemExit("STOP: the text of the paper is missing. Save the text of arXiv 2503.09212 version 3 as "
                         "inputs/paper-v3.txt (see the top README); the code reads the dictionary and Table B1 from it.")
    if not os.path.exists(os.path.join(a.data, "postings.csv")):
        subprocess.run([sys.executable, os.path.join(HERE, "make_fake.py"), paper, a.data], check=True)
    checks = []

    sys.path.insert(0, code)
    import paper_lists
    cfg = json.load(open(os.path.join(code, "settings.json")))
    text = open(os.path.join(a.data, "paper-v3.txt"), encoding="utf-8").read()
    terms = paper_lists.genai_terms(text, cfg["paper_markers"])
    b1 = paper_lists.table_b1(text, cfg["paper_markers"])
    # counts read off Section 3.3 and Table B1 of the paper by eye (a check of the parser, not a result)
    checks.append(("paper list: 18 GenAI terms, from 'generative AI' to 'prompt engineer'", len(terms), 18,
                   len(terms) == 18 and terms[0] == "generative AI" and terms[-1] == "prompt engineer"))
    checks.append(("paper list: 14 cognitive Lightcast skills in Table B1", len(b1["cognitive"]), 14,
                   len(b1["cognitive"]) == 14 and "Statistical Analysis" in b1["cognitive"]))
    checks.append(("paper list: 22 social Lightcast skills in Table B1", len(b1["social"]), 22,
                   len(b1["social"]) == 22 and "Verbal Communication Skills" in b1["social"]))
    checks += dense_check(code)

    out = tempfile.mkdtemp(prefix="t1190-")
    run = subprocess.run([sys.executable, os.path.join(code, "run_all.py"), a.data, "--out", out],
                         capture_output=True, text=True)
    if run.returncode != 0:
        checks.append(("chain runs on the made-up files", run.returncode, 0, False))
        print(run.stderr[-2000:])
    else:
        t3 = pd.read_csv(os.path.join(out, "table3.tsv"), sep="\t")
        cn = pd.read_csv(os.path.join(out, "counts.tsv"), sep="\t").set_index("step")["count"]
        truth = json.load(open(os.path.join(a.data, "truth.json")))
        for k in ("genai_postings_from_post_month", "firms", "occupations", "genai_roles"):
            checks.append((f"sample: {k} equals what the generator wrote", int(cn[k]), truth[k], int(cn[k]) == truth[k]))
        o = oracle.run(a.data)
        checks.append(("cells: N equals the independent re-computation", int(t3["N"][0]), o["N"], int(t3["N"][0]) == o["N"]))
        for i in range(5):
            b, ob = float(t3["beta"][i]), o["beta"][i]
            checks.append((f"model {i + 1}: beta equals the independent re-computation", b, ob,
                           abs(b - ob) <= 1e-6 * max(1.0, abs(ob))))
            m, om = float(t3["mean_dv"][i]), o["mean"][i]
            checks.append((f"model {i + 1}: mean of the outcome equals the re-computation", m, om, abs(m - om) <= 1e-9 * max(1, abs(om))))
        checks.append(("direction: the decline the generator planted in social intensity shows", float(t3["beta"][1]), "< 0",
                       float(t3["beta"][1]) < 0))
        checks.append(("direction: the rise the generator planted in other skills shows", float(t3["beta"][4]), "> 0",
                       float(t3["beta"][4]) > 0))
    shutil.rmtree(out, ignore_errors=True)

    tmp = tempfile.mkdtemp(prefix="t1190m-")
    for fn in ("postings.csv", "posting_skills.csv", "paper-v3.txt"):
        os.symlink(os.path.abspath(os.path.join(a.data, fn)), os.path.join(tmp, fn))
    run = subprocess.run([sys.executable, os.path.join(code, "run_all.py"), tmp, "--out", os.path.join(tmp, "o")],
                         capture_output=True, text=True)
    msg = (run.stdout + run.stderr).strip().splitlines()[-1:] or [""]
    checks.append(("missing match file: clear stop", msg[0][:len("STOP: input missing")], "STOP: input missing",
                   run.returncode != 0 and "STOP: input missing" in msg[0]))
    shutil.rmtree(tmp, ignore_errors=True)

    lines = [f"{'PASS' if ok else 'FAIL'}\t{name}\t{x}\t{y}" for name, x, y, ok in checks]
    text_out = "result\tcheck\tours\tcompared with\n" + "\n".join(lines) + "\n"
    print(text_out)
    if a.out:
        open(a.out, "w").write(text_out)
    nfail = sum(not c[3] for c in checks)
    print(f"{len(checks) - nfail} passed, {nfail} failed")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
