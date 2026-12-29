"""Read the two word lists that the paper prints, from the paper's own text, at run time.

1. The GenAI dictionary (Section 3.3): the quoted terms between the sentence that opens with
   "Our dictionary comprises" and the sentence that opens with "We deliberately restrict".
2. The Lightcast skills of Table B1 (Appendix B): the names in brackets after each keyword, in the
   rows "Cognitive skills" and "Social skills".

Nothing of either list is typed in this code. If the text does not have the expected shape, the run stops.
"""
import re


def _between(text, start, end):
    i = text.find(start)
    j = text.find(end, i + 1)
    if i < 0 or j < 0:
        raise SystemExit(f"STOP: paper text has no passage from '{start}' to '{end}'.")
    return text[i:j]


def _flat(s):
    s = re.sub(r"=== PAGE \d+ ===", " ", s)
    return re.sub(r"\s+", " ", s)


def genai_terms(text, cfg):
    part = _flat(_between(text, cfg["dict_start"], cfg["dict_end"]))
    terms = re.findall(r"[\u201c\"]([^\u201d\"]+)[\u201d\"]", part)
    terms = [t.strip().rstrip(",.;").strip() for t in terms]
    terms = [t for t in terms if t]
    if len(terms) < 10:
        raise SystemExit(f"STOP: only {len(terms)} GenAI terms found in the paper text.")
    return terms


def table_b1(text, cfg):
    part = _flat(_between(text, cfg["b1_start"], cfg["b1_end"]))
    i = part.find("Cognitive skills", part.find("Skills/Keywords"))
    j = part.find("Social skills", i + 1)
    if i < 0 or j < 0:
        raise SystemExit("STOP: rows of Table B1 not found in the paper text.")
    out = {}
    for name, chunk in (("cognitive", part[i:j]), ("social", part[j:])):
        names = []
        for inside in re.findall(r"\(([^)]*)\)", chunk):
            names += [x.strip() for x in inside.split(",") if x.strip()]
        out[name] = names
    if min(len(v) for v in out.values()) < 5:
        raise SystemExit("STOP: Table B1 lists look too short.")
    return out


def term_pattern(term):
    """Whole-word, case-insensitive pattern; any run of white space between words; other characters literal."""
    words = [re.escape(w) for w in term.split()]
    return r"(?<![A-Za-z0-9])" + r"\s+".join(words) + r"(?![A-Za-z0-9])"


def genai_regex(terms):
    return re.compile("|".join(term_pattern(t) for t in terms), flags=re.IGNORECASE)
