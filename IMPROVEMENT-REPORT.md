# Improvement report: generative AI adoption and the demand for social skills within roles

| | |
|---|---|
| Study | How Generative AI Adoption Alters the Demand for Cognitive and Social Skills Within Roles: A Skill-Centric Analysis |
| Authors | Piyush Gulati, Arianna Marchetti, Phanish Puranam and Victoria Sevcenko, 2026 |
| Version used | arXiv 2503.09212, version 3, August 2026 (https://arxiv.org/abs/2503.09212v3) |
| Census score before | 3 of 7: method described in detail; no code or data published |
| Census score after | 4 of 7: code written from the paper, from the postings as the paper describes them to the main number; it cannot run without the Lightcast postings and the authors' match of employers to public firms; mark "our code, never run on the authors' data" |
| Date | 29 December 2026 |
| Done by | Claude Opus, under the census project's improvement protocol |
| Cost | 5.29 dollars at API list prices: 2.53 for the searches, the code and its checks and 2.76 for the second check and this repository |

## 1. Summary
The authors published no code and no data, and their job postings are sold by Lightcast. This repository adds code written from the paper that goes from postings to the main number of Table 3 (in roles that adopted generative AI, social skill intensity fell by 0.111 points, 3.4 percent of the mean), tested on made-up files shaped like the postings. The new score means the whole chain is public and tested, but it has never been run on the authors' data, so the printed number is not reproduced.

## 2. What the authors published
The paper (three arXiv versions; version 3 prints the number scored). No code, no data, no supplement. Searched on 29 December 2026: GitHub repositories (three queries, no result), DataCite (no candidate), the arXiv page (no code or data link, version 3 still the latest), Zenodo (no record by these authors), openICPSR (server error). At the score, on 25 December 2026, the authors' pages at INSEAD and Singapore Management University refused the script or asked for a bot check, and the page at University College London did not answer; they were not tried again.

## 3. What was improved
`code/` holds the chain in Python. It reads the generative AI dictionary (Section 3.3) and the Lightcast skills of Table B1 from the paper's own text at run time. It keeps postings of January 2022 to December 2024 by employers matched to public firms, flags postings whose text holds a dictionary term, keeps the firms with such a posting from November 2022 on and all their postings in the six-digit occupations of those postings, and marks a role as a generative AI role when any sample firm posted it with a term from November 2022 on. It computes social and cognitive skill intensity per posting (percent of all skills) and the three skill counts (inverse hyperbolic sine), averages them by firm, role and month, and runs the regression of equation (2): weights equal to postings in the cell, firm-role and month fixed effects, errors clustered by firm and by role. The main output is the coefficient divided by the mean of the outcome. All five models of Table 3 come out of one command.

`test/` holds a generator of made-up files, an independent re-computation, the checks and the planted errors. `code/settings.json` holds every open choice as a switch.

## 4. How it was checked
All checks run on made-up files, never on the authors' data. The parser reads 18 dictionary terms, 14 cognitive and 22 social Lightcast skills, the numbers of names in the paper's lists. The estimator equals a dense regression with every dummy (coefficient and two-way clustered standard error, within 1e-8). The firms, occupations, generative AI roles and generative AI postings found by the chain equal those the generator wrote. All five coefficients, means and the number of cells equal an independent re-computation written apart (plain file reading, its own text matching, a sparse dummy regression). The planted decline in social intensity shows with the right sign. A missing input stops the run with a clear message. Ten planted errors (weights left out, keywords before November 2022 counted, treatment at the firm-role level, skills joined by row order, postings without skills set to zero, occupation filter left out, month effects left out, cell sums for cell means, a wrong first month, repeated skill tags counted twice) each made the checks fail. A run from a clean copy gave identical files. A second check by a new agent wrote its own version of the main step from the paper before reading this code; on the made-up files it gave the same coefficient and mean, and five more errors planted by that agent (a wrong weight, a case-sensitive keyword match, a weighted divisor, cells keyed without the firm, a post period from December 2022) each made the checks fail.

## 5. What it does not do
It does not reproduce the printed number: the postings were not obtained. It does not match employers to public firms: the paper does not say how this was done, so the match is a missing input. It does not rebuild the validation against O*NET, Bick et al. (2024) or Eloundou et al. (2023), the cross-section of Section 4.2, the monthly estimates of Figure 5 or the analyses of Sections 5 and 6. The numbers it gives on made-up files mean nothing about the labour market.

## 6. Choices the paper does not state
How dictionary terms are matched to text: whole words, case ignored (a rule that matches the start of a word, or a substring, would also count "LLMs", "GPT-4o" or "prompt engineering"; a substring rule would also count words such as "enrollment" for "LLM"; this may matter). Treatment by role across all sample firms, as Section 3.4 says, not by firm and role. Postings without skills are dropped. A skill tagged twice in one posting counts once. The mean that divides the coefficient is the plain mean over cells. The small-sample factor of the standard errors. The column names of the Lightcast files. Each choice, its default and its place in the paper are in `out/choices.tsv`.

## 7. How to get the data
Lightcast job postings and their skill tags (taxonomy release of April 2025): sold by Lightcast under licence; not obtained. The match of Lightcast employer names to US public firms: made by the authors, method not stated, not published; not obtained. The paper text: arXiv, version 3. The repository holds no data; `inputs/MISSING-INPUTS.txt` describes the three files the chain needs.

## 8. How to run it
Python 3.11 with numpy 1.26, pandas 2.2 and scipy 1.13; PyMuPDF to turn the paper into text. From the folder `improved/`. First place the text of the paper (arXiv 2503.09212, version 3) at `inputs/paper-v3.txt`, as the top README says: the code reads the dictionary of Section 3.3 and the skills of Table B1 from it, and so do the tests. On made-up files: `python3 test/test_all.py` (it writes the made-up files to `test/fake/` when they are missing, then runs every check), then `python3 test/planted.py`. With the Lightcast files and the match file in a folder that also holds `paper-v3.txt`: `python3 code/run_all.py <inputs folder>`; results go to `out/` (`table3.tsv`, `counts.tsv`, `main.txt`).

## 9. Files
`code/`: `run_all.py` (one command), `build.py` (postings to firm-role-month cells), `hdfe.py` (weighted fixed-effects regression, two-way clustering), `paper_lists.py` (reads the printed lists from the paper text), `settings.json` (switches). `test/`: `make_fake.py`, `oracle.py`, `test_all.py`, `planted.py`. `out/`: `checks.txt`, `planted.txt`, `choices.tsv`, and `fake-run/` (the chain's output on the made-up files, which means nothing about the labour market). `log/`: `frozen.txt` (the choices written before any result), `search.txt` and `datacite.tsv` (the search for the authors' materials), `test_all.log`, `fake-run.log`, `clean-copy.txt`. `inputs/`: `SOURCES.tsv` and `MISSING-INPUTS.txt`. Nothing of the authors is included.
