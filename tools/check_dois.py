"""Verify every DOI in a BibTeX file against Crossref (title prefix and first author surname).

Usage: python tools/check_dois.py paper/refs.bib   -> exit code 1 on any mismatch.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
import urllib.parse
import urllib.request


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def entries(text: str):
    for m in re.finditer(r"@\w+\{([^,]+),(.*?)\n\}", text, re.S):
        key, body = m.group(1), m.group(2) + "\n"
        field = lambda f: (re.search(rf"{f}\s*=\s*[{{\"](.+?)[}}\"],?\s*\n", body, re.S) or [None, None])[1]
        yield key, field("doi"), field("title"), field("author")


def main(path: str) -> int:
    bad = 0
    for key, doi, title, author in entries(open(path, encoding="utf-8").read()):
        if not doi:
            print(f"SKIP {key}: no DOI")
            continue
        url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
        req = urllib.request.Request(url, headers={"User-Agent": "doi-check/1.0 (course project)"})
        try:
            msg = json.load(urllib.request.urlopen(req, timeout=30))["message"]
        except Exception as e:
            print(f"FAIL {key}: {doi} -> {e}")
            bad += 1
            continue
        ct = (msg.get("title") or [""])[0]
        fam = ((msg.get("author") or [{}])[0].get("family") or (msg.get("editor") or [{}])[0].get("family") or "")
        bib_title = re.sub(r"[{}]", "", title or "")
        first = re.sub(r"[{}]", "", (author or "").split(" and ")[0]).split(",")[0].strip()
        ok_t = norm(bib_title)[:40] in norm(ct) or norm(ct)[:40] in norm(bib_title)
        ok_a = (not fam) or norm(fam) in norm(first) or norm(first) in norm(fam)
        status = "OK  " if ok_t and ok_a else "FAIL"
        bad += status == "FAIL"
        print(f"{status} {key}: {doi} | crossref: {ct[:70]} / {fam}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
