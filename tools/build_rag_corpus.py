"""Build a citation-preserving corpus from the exact course-linked materials.

No evaluation answers are stored. Chunk IDs derive from source structure.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path
from bs4 import BeautifulSoup

ACT_URL = "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=OJ:L_202401689"
MAG_URL = "https://www.vatican.va/content/leo-xiv/en/encyclicals/documents/20260515-magnifica-humanitas.html"


def clean(text):
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"(\d)\s*\^\s*(\d+)", r"\1^\2", text)
    return re.sub(r"\s+([.,;:])", r"\1", text)


def text_of(node):
    return clean(node.get_text(" ", strip=True))


def split_text(text, limit=230, overlap=35):
    words = text.split()
    if len(words) <= limit:
        return [text]
    # Word windows retain the full source; evidence expansion reunites parents.
    return [
        " ".join(words[i : i + limit]) for i in range(0, len(words), limit - overlap)
    ]


def build(raw_dir, script_path):
    chunks = []
    parents = {}
    sources = []

    def add(doc, key, title, citation, text, url, **meta):
        text = clean(text)
        if not text:
            return
        pid = f"{doc}:{key}"
        parent = dict(
            id=pid, doc=doc, title=title, citation=citation, text=text, url=url, **meta
        )
        parents[pid] = parent
        for i, part in enumerate(split_text(text)):
            chunks.append(dict(parent, id=f"{pid}:{i}", parent_id=pid, text=part))

    for doc, name, url in [
        ("act", "ai_act.html", ACT_URL),
        ("magnifica", "magnifica_humanitas.html", MAG_URL),
    ]:
        path = raw_dir / name
        data = path.read_bytes()
        sources.append(
            dict(
                doc=doc,
                url=url,
                filename=name,
                sha256=hashlib.sha256(data).hexdigest(),
                bytes=len(data),
            )
        )
        soup = BeautifulSoup(data, "html.parser")
        for sup in soup.select("sup, .oj-super"):
            sup.replace_with("^" + sup.get_text(strip=True))
        for a in soup.find_all("a", href=re.compile(r"#(?:_ftn|ntr)")):
            a.decompose()
        if doc == "act":
            for art in soup.find_all("div", id=re.compile(r"^art_\d+$")):
                num = int(art["id"].split("_")[1])
                tit = art.find(id=f"art_{num}.tit_1")
                title = text_of(tit) if tit else f"Article {num}"
                numbered = art.find_all(
                    "div", id=re.compile(r"^\d{3}\.\d{3}$"), recursive=False
                )
                if numbered:
                    for para in numbered:
                        pn = int(para["id"].split(".")[1])
                        add(
                            doc,
                            f"art_{num}_{pn}",
                            title,
                            f"AI Act, Article {num}({pn})",
                            text_of(para),
                            url + f"#art_{num}",
                            article=num,
                            paragraph=pn,
                            kind="article",
                        )
                elif num == 3:
                    for tab in art.find_all("table", recursive=False):
                        text = text_of(tab)
                        m = re.match(r"\((\d+)\)", text)
                        if m:
                            pn = int(m[1])
                            add(
                                doc,
                                f"art_3_{pn}",
                                title,
                                f"AI Act, Article 3({pn})",
                                text,
                                url + "#art_3",
                                article=3,
                                paragraph=pn,
                                kind="article",
                            )
                else:
                    body = " ".join(
                        text_of(n)
                        for n in art.find_all(recursive=False)
                        if n is not tit and "oj-ti-art" not in n.get("class", [])
                    )
                    add(
                        doc,
                        f"art_{num}",
                        title,
                        f"AI Act, Article {num}",
                        body,
                        url + f"#art_{num}",
                        article=num,
                        kind="article",
                    )
            for recital in soup.find_all("div", id=re.compile(r"^rct_\d+$")):
                num = int(recital["id"].split("_")[1])
                add(
                    doc,
                    f"recital_{num}",
                    "Preamble",
                    f"AI Act, Recital {num}",
                    text_of(recital),
                    url + f"#rct_{num}",
                    kind="recital",
                    recital=num,
                )
            for annex in soup.find_all("div", id=re.compile(r"^anx_[IVX]+$")):
                roman = annex["id"].split("_")[1]
                add(
                    doc,
                    "annex_" + roman,
                    "Annex " + roman,
                    f"AI Act, Annex {roman}",
                    text_of(annex),
                    url + "#" + annex["id"],
                    kind="annex",
                    annex=roman,
                )
        else:
            heading = "Magnifica Humanitas"
            for node in soup.find_all(["p", "h1", "h2", "h3"]):
                text = text_of(node)
                m = re.match(r"^(\d{1,3})\.\s+(.+)", text)
                if m and len(text.split()) > 12:
                    n = int(m[1])
                    add(
                        doc,
                        f"para_{n}",
                        heading,
                        f"Magnifica Humanitas, paragraph {n}",
                        text,
                        url,
                        paragraph=n,
                        kind="paragraph",
                    )
                elif (
                    3 < len(text) < 160
                    and not re.match(r"^\[\d+", text)
                    and (node.name.startswith("h") or node.find(["b", "strong"]))
                ):
                    heading = text
    if script_path and script_path.exists():
        from pypdf import PdfReader

        data = script_path.read_bytes()
        reader = PdfReader(script_path)
        sources.append(
            dict(
                doc="script",
                filename=script_path.name,
                sha256=hashlib.sha256(data).hexdigest(),
                bytes=len(data),
                pages=len(reader.pages),
            )
        )
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if len(text.split()) >= 25:
                add(
                    "script",
                    f"page_{i+1}",
                    "Course script",
                    f"Course script, PDF page {i+1}",
                    text,
                    "course:script-2026.pdf",
                    page=i + 1,
                    kind="script",
                )
    article_ids = {
        p.get("article")
        for p in parents.values()
        if p["doc"] == "act" and p.get("kind") == "article"
    }
    assert article_ids == set(range(1, 114)), (
        "Missing AI Act article",
        set(range(1, 114)) - article_ids,
    )
    assert "magnifica:para_178" in parents
    return dict(version=1, sources=sources, parents=parents, chunks=chunks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--script", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    result = build(args.raw, args.script)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    from collections import Counter

    print(
        "CORPUS",
        len(result["parents"]),
        len(result["chunks"]),
        dict(Counter(p["doc"] for p in result["parents"].values())),
    )
