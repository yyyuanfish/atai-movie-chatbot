"""Preserve independent HTML subparagraphs without changing retrieval text."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from bs4 import BeautifulSoup


def build(html_path, corpus_path):
    raw = Path(html_path).read_bytes()
    soup = BeautifulSoup(raw, "html.parser")
    for sup in soup.find_all("sup"):
        sup.replace_with("^" + sup.get_text(strip=True))
    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    parents = {}
    clean = lambda s: re.sub(r"\s+([.,;:])", r"\1", re.sub(r"\s+", " ", s).strip())
    for node in soup.find_all("div", id=re.compile(r"^\d{3}\.\d{3}$")):
        # Lists/tables need their introductory sentence; do not detach them.
        children = node.find_all(recursive=False)
        if not 2 <= len(children) <= 4 or any(c.name != "p" for c in children):
            continue
        blocks = [clean(c.get_text(" ", strip=True)) for c in children]
        if any(len(b.split()) < 25 for b in blocks):
            continue
        article, paragraph = map(int, node["id"].split("."))
        pid = f"act:art_{article}_{paragraph}"
        parent = corpus["parents"].get(pid)
        if parent and clean(" ".join(blocks)) == clean(parent["text"]):
            parents[pid] = blocks
    return {"source_sha256": hashlib.sha256(raw).hexdigest(), "parents": parents}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--html", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    data = build(a.html, a.corpus)
    Path(a.output).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "Preserved HTML subparagraphs for", len(data["parents"]), "source paragraphs."
    )
