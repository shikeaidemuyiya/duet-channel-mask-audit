"""用 Crossref 逐条核对 references.bib 的卷/期/页/年，输出差异表。

不修改 .bib：只报告"书目字段 vs Crossref 记录"，由人判定是改 bib 还是保留
（会议论文集常无 Crossref 记录，需要按出版方页面另行核）。

用法：
    python -m experiments.verify_bib [--bib PATH] [--out PATH]
输出：
    results/tables/bib_verification.md
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import time
import urllib.parse
import urllib.request

TAB = os.path.join(os.path.dirname(__file__), "..", "..", "results", "tables")
API = "https://api.crossref.org/works"
UA = "duet-protocol-audit/1.0 (bibliographic check)"


def parse_bib(path: str) -> list[dict]:
    text = open(path, encoding="utf-8").read()
    body = re.sub(r"(?m)^%.*$", "", text)
    out = []
    for block in body.split("@")[1:]:
        m = re.match(r"(\w+)\{([^,]+),", block.strip())
        if not m:
            continue
        kind, key = m.group(1), m.group(2)
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*\{(.*?)\}\s*,?\s*\n", block, re.S):
            fields[fm.group(1).lower()] = " ".join(fm.group(2).split())
        out.append({"kind": kind, "key": key, **fields})
    return out


def _norm(s: str) -> str:
    s = re.sub(r"\\[a-zA-Z]+\{?|[{}\\]", "", s or "")
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return " ".join(s.split())


def query(title: str, rows: int = 5) -> list[dict]:
    url = API + "?" + urllib.parse.urlencode(
        {"query.bibliographic": title, "rows": rows, "select": "title,container-title,volume,issue,page,issued,DOI,type"}
    )
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["message"]["items"]


def best(title: str, items: list[dict]) -> tuple[float, dict | None]:
    bt, bi = 0.0, None
    for it in items:
        t = " ".join(it.get("title") or [])
        sc = difflib.SequenceMatcher(None, _norm(title), _norm(t)).ratio()
        if sc > bt:
            bt, bi = sc, it
    return bt, bi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bib", default=os.path.join(os.path.dirname(__file__), "..", "..", "..", "04_稿件", "references.bib"))
    ap.add_argument("--out", default=os.path.join(TAB, "bib_verification.md"))
    a = ap.parse_args()

    entries = parse_bib(a.bib)
    rows = []
    for e in entries:
        title = e.get("title", "")
        try:
            items = query(title)
            sc, it = best(title, items)
        except Exception as exc:  # noqa: BLE001
            rows.append({"key": e["key"], "score": 0.0, "err": str(exc)[:60], "e": e})
            time.sleep(0.4)
            continue
        rows.append(
            {
                "key": e["key"],
                "score": sc,
                "e": e,
                "cr_title": " ".join((it or {}).get("title") or [])[:110],
                "cr_venue": " ".join((it or {}).get("container-title") or [])[:60],
                "cr_vol": (it or {}).get("volume") or "",
                "cr_issue": (it or {}).get("issue") or "",
                "cr_page": (it or {}).get("page") or "",
                "cr_year": ((it or {}).get("issued", {}).get("date-parts") or [[None]])[0][0],
                "cr_doi": (it or {}).get("DOI") or "",
                "cr_type": (it or {}).get("type") or "",
            }
        )
        time.sleep(0.4)

    lines = [
        "# 文献逐条核对（Crossref）",
        "",
        "由 `code/experiments/verify_bib.py` 生成。`score` 是标题相似度；"
        "**只对 score ≥ 0.90 的行把 Crossref 当作同一篇**，其余需要按出版方页面人工判。",
        "",
        "| key | score | bib venue | CR venue | bib vol/iss/pg | CR vol/iss/pg | bib yr | CR yr | DOI |",
        "|---|---:|---|---|---|---|---:|---:|---|",
    ]
    for r in rows:
        e = r["e"]
        bv = (e.get("journal") or e.get("booktitle") or e.get("howpublished") or "")[:46]
        bp = "/".join(x for x in [e.get("volume", ""), e.get("number", ""), e.get("pages", "")] if x)
        cp = "/".join(x for x in [r.get("cr_vol", ""), r.get("cr_issue", ""), r.get("cr_page", "")] if x)
        lines.append(
            f"| `{r['key']}` | {r['score']:.2f} | {bv} | {r.get('cr_venue','')} | {bp} | {cp} | "
            f"{e.get('year','')} | {r.get('cr_year','')} | {r.get('cr_doi','')} |"
        )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"wrote {a.out} ({len(rows)} entries)")


if __name__ == "__main__":
    main()
