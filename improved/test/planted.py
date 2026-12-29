"""Plant one error at a time in a copy of code/ and confirm that test/test_all.py then fails.

    python3 test/planted.py [--out <file>]

Each plant replaces one exact piece of text that must occur once; a plant that cannot be applied counts as a failure
of this harness, never as a pass.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "code")

PLANTS = [
    ("P1 weights left out of the regression", "hdfe.py",
     "    w = np.asarray(w, float)\n", "    w = np.ones(len(np.asarray(w)))\n"),
    ("P2 treatment taken from keywords before November 2022 too", "build.py",
     'g_post = p[p["genai"] & post]', 'g_post = p[p["genai"]]'),
    ("P3 treatment at the firm-role level", "settings.json",
     '"treatment_level": "role"', '"treatment_level": "firm_role"'),
    ("P4 skills joined to postings by row order, not by posting id", "build.py",
     's = s.merge(k, how="left", left_on="id", right_index=True)',
     's = pd.concat([s.reset_index(drop=True), k.reset_index(drop=True).reindex(range(len(s)))], axis=1)'),
    ("P5 postings without skills given intensity 0", "settings.json",
     '"no_skill_postings": "drop"', '"no_skill_postings": "zero"'),
    ("P6 occupation filter left out", "build.py",
     'p["firm"].isin(firms) & p["soc"].isin(socs)', 'p["firm"].isin(firms)'),
    ("P7 month fixed effects left out", "run_all.py",
     '[fr, cells["month"]]', '[fr]'),
    ("P8 cell sum instead of cell average (wrong aggregation)", "build.py",
     'soc_int=("soc_int", "mean")', 'soc_int=("soc_int", "sum")'),
    ("P9 window opens in December 2021", "settings.json",
     '"first_month": "2022-01"', '"first_month": "2021-12"'),
    ("P10 repeated skill tags counted twice", "settings.json",
     '"dedupe_skills_within_posting": true', '"dedupe_skills_within_posting": false'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--data", default=os.path.join(HERE, "fake"))
    a = ap.parse_args()
    lines, bad = [], 0
    for name, fn, old, new in PLANTS:
        tmp = tempfile.mkdtemp(prefix="p1190-")
        dst = os.path.join(tmp, "code")
        shutil.copytree(CODE, dst, ignore=shutil.ignore_patterns("__pycache__"))
        src = open(os.path.join(dst, fn)).read()
        if src.count(old) != 1:
            lines.append(f"HARNESS FAIL\t{name}\ttext to replace found {src.count(old)} times")
            bad += 1
            continue
        open(os.path.join(dst, fn), "w").write(src.replace(old, new))
        r = subprocess.run([sys.executable, os.path.join(HERE, "test_all.py"), "--code", dst, "--data", a.data],
                           capture_output=True, text=True)
        failed = [l.split("\t")[1] for l in r.stdout.splitlines() if l.startswith("FAIL\t")]
        caught = r.returncode != 0
        bad += not caught
        lines.append(f"{'CAUGHT' if caught else 'MISSED'}\t{name}\t{len(failed)} checks failed: {'; '.join(failed)[:300]}")
        shutil.rmtree(tmp, ignore_errors=True)
    text = "result\tplanted error\tchecks that failed\n" + "\n".join(lines) + "\n"
    print(text)
    if a.out:
        open(a.out, "w").write(text)
    print(f"{len(PLANTS) - bad} of {len(PLANTS)} planted errors caught")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
