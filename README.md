# Improvement of "How Generative AI Adoption Alters the Demand for Cognitive and Social Skills Within Roles: A Skill-Centric Analysis" (Gulati, Marchetti, Puranam and Sevcenko)

arXiv 2503.09212, version 3, August 2026, https://arxiv.org/abs/2503.09212v3

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, for the chain from Lightcast job postings to Table 3 (the change in social and cognitive skill intensity in roles that
adopted generative AI, after the launch of ChatGPT), with tests on made-up files. It has never run on the authors' data. Everything is in
`improved/`. It holds none of the authors' materials and no input data.

## Where to get the original materials

- **The paper**: https://arxiv.org/abs/2503.09212v3 (PDF: https://arxiv.org/pdf/2503.09212v3). The authors published no code and no data for it.
  Section 2 of the report lists the places searched.
- **The text of the paper** (needed by the code and by the tests): the code reads the generative AI dictionary of Section 3.3 and the Lightcast
  skills of Table B1 (Appendix B) from a plain-text copy of the paper at run time; neither list is typed in the code. Download the version 3 PDF
  and save its text as `improved/inputs/paper-v3.txt`, for example with PyMuPDF:

      python3 -c "import fitz; d = fitz.open('2503.09212v3.pdf'); open('inputs/paper-v3.txt', 'w', encoding='utf-8').write(''.join(p.get_text() for p in d))"

  The run stops with a message if the two passages are not found. The checks expect 18 dictionary terms, 14 cognitive and 22 social skills.
- **Lightcast job postings and their skill tags** (US, January 2022 to December 2024; skills taxonomy of April 2025): sold by Lightcast under
  licence. Not obtained.
- **The match of Lightcast employer names to US public firms**: made by the authors; the paper does not say how. Not published.
  `improved/inputs/MISSING-INPUTS.txt` describes the files and columns the code expects.

## Running

Python 3 with numpy, pandas and scipy (and PyMuPDF for the text of the paper). From `improved/`, with `inputs/paper-v3.txt` in place:

    python3 test/test_all.py     # writes made-up files to test/fake/ when missing, then runs every check (23)
    python3 test/planted.py      # ten planted errors, each must make the checks fail

On real files, in one folder with `paper-v3.txt`: `python3 code/run_all.py <inputs folder>`. Every open choice is a switch in
`code/settings.json`; `out/choices.tsv` gives each one with its place in the paper.
