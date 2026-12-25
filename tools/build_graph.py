"""Refresh the public film snapshot from Wikidata. Never called at startup."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.parse import quote, urlencode
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from rdflib import Graph, Literal, URIRef, Namespace
from rdflib.namespace import RDFS, XSD

WD = Namespace("http://www.wikidata.org/entity/")
WDT = Namespace("http://www.wikidata.org/prop/direct/")
# English Wikipedia article titles resolve homonyms without guessing entity IDs.
DIRECTORS = [
    "Christopher Nolan",
    "Denis Villeneuve",
    "Hayao Miyazaki",
    "Bong Joon Ho",
    "Wes Anderson",
    "Greta Gerwig",
    "Sofia Coppola",
    "Ridley Scott",
    "Martin Scorsese",
    "Steven Spielberg",
    "Quentin Tarantino",
    "David Fincher",
    "Alfred Hitchcock",
    "Stanley Kubrick",
    "James Cameron",
    "Akira Kurosawa",
    "Yasujirō Ozu",
    "Isao Takahata",
    "Makoto Shinkai",
    "Wong Kar-wai",
    "Ang Lee",
    "Zhang Yimou",
    "Edward Yang",
    "Park Chan-wook",
    "Hirokazu Kore-eda",
    "Céline Sciamma",
    "Agnès Varda",
    "Claire Denis",
    "Chloé Zhao",
    "Kathryn Bigelow",
    "Jane Campion",
    "Sam Mendes",
    "Steven Soderbergh",
    "Lewis Milestone",
    "Guillermo del Toro",
    "Pedro Almodóvar",
    "Alfonso Cuarón",
    "Spike Lee",
    "Jordan Peele",
    "Barry Jenkins",
    "Damien Chazelle",
    "Richard Linklater",
    "David Lynch",
    "George Lucas",
    "Francis Ford Coppola",
    "Peter Jackson",
    "Lana Wachowski",
    "Brad Bird",
    "Pete Docter",
    "Andrew Stanton",
    "John Lasseter",
    "Tim Burton",
    "Nora Ephron",
    "Nancy Meyers",
    "Ava DuVernay",
    "Paul Thomas Anderson",
    "Coen brothers",
    "George Miller (filmmaker)",
    "Yorgos Lanthimos",
    "David Lean",
    "Satyajit Ray",
    "Mira Nair",
    "Wim Wenders",
    "Jacques Demy",
    "François Truffaut",
    "Patty Jenkins",
    "Robert Zemeckis",
    "Ryan Coogler",
    "Paul Verhoeven",
    "Sergio Leone",
    "John Carpenter",
    "Rian Johnson",
    "Edgar Wright",
    "Taika Waititi",
    "Rob Reiner",
    "Ron Howard",
    "Clint Eastwood",
    "Robert Wise",
    "Lulu Wang (filmmaker)",
    "David Yates",
    "Gore Verbinski",
    "Jon Favreau",
    "Joss Whedon",
    "Sam Raimi",
    "Robert Eggers",
    "Ari Aster",
    "M. Night Shyamalan",
    "Ben Affleck",
    "James Gunn",
    "Shawn Levy",
    "Chris Columbus (filmmaker)",
]
PROPERTIES = "P57 P58 P86 P161 P162 P136 P495 P364 P166 P1411 P144 P272 P344 P1040 P915 P2515 P750 P725".split()
USER_AGENT = "ATAI-MovieQA/1.0 (https://github.com/yyyuanfish/atai-movie-chatbot)"


def query(source, cache):
    dest = cache / (hashlib.sha256(source.encode()).hexdigest() + ".json")
    if not dest.exists():
        url = "https://query.wikidata.org/sparql?" + urlencode(
            {"query": source, "format": "json"}
        )
        for attempt in range(6):
            try:
                time.sleep(1)
                with urlopen(
                    Request(url, headers={"User-Agent": USER_AGENT}), timeout=78
                ) as response:
                    rows = json.load(response)["results"]["bindings"]
                dest.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
                break
            except (OSError, URLError, ValueError) as exc:
                print(
                    "Request failed",
                    type(exc).__name__,
                    getattr(exc, "code", ""),
                    flush=True,
                )
                if attempt == 5:
                    raise
                delay = (
                    int(exc.headers.get("Retry-After", 30))
                    if isinstance(exc, HTTPError) and exc.code == 429
                    else 4 * 2**attempt
                )
                time.sleep(delay)
    return [
        {k: v["value"] for k, v in row.items()}
        for row in json.loads(dest.read_text(encoding="utf8"))
    ]


def batches(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def discover(cache, language):
    movies = {}
    for names in batches(DIRECTORS, 12):
        pages = " ".join(
            "<https://en.wikipedia.org/wiki/"
            + quote(x.replace(" ", "_"), safe="().-")
            + ">"
            for x in names
        )
        rows = query(
            """SELECT DISTINCT ?movie ?title ?imdb ?year ?director WHERE {
           VALUES ?article { """
            + pages
            + """ }
           ?article schema:about ?director .
           ?movie wdt:P57 ?director ; wdt:P31/wdt:P279* wd:Q11424 ;
                  wdt:P345 ?imdb ; wdt:P577 ?date ; rdfs:label ?title .
           FILTER(LANG(?title)="""
            + json.dumps(language)
            + """ && STRSTARTS(?imdb,"tt"))
           BIND(YEAR(?date) AS ?year)
           FILTER(?year >= 1930 && ?year <= 2025)
        }""",
            cache,
        )
        for r in rows:
            key = r["movie"].rsplit("/", 1)[1]
            value = (r["title"], r["imdb"], int(r["year"]))
            if key not in movies or value[2] < movies[key][2]:
                movies[key] = value
        print("Discovered", len(movies), "titles", flush=True)
    return movies


def build(cache, out):
    # Recent Wikidata records often keep a shared international label (mul)
    # without duplicating it as an English-specific label.
    english = discover(cache, "en")
    international = discover(cache, "mul")
    catalog = {**international, **english}
    print("Distinct films", len(catalog), flush=True)
    if not catalog:
        raise ValueError("No films discovered")
    graph = Graph()
    graph.add((WD.Q11424, RDFS.label, Literal("film", lang="en")))
    for mid, (title, imdb, year) in catalog.items():
        graph.add((WD[mid], RDFS.label, Literal(title, lang="en")))
        graph.add((WD[mid], WDT.P345, Literal(imdb)))
        graph.add((WD[mid], WDT.P31, WD.Q11424))
        graph.add((WD[mid], WDT.P577, Literal(str(year), datatype=XSD.gYear)))
    labels = {}
    for ids in batches(sorted(catalog), 75):
        values = " ".join("wd:" + k for k in ids)
        props = " ".join("wdt:" + k for k in PROPERTIES)
        rows = query(
            """SELECT DISTINCT ?m ?p ?o ?name (LANG(?name) AS ?language) WHERE {
          VALUES ?m { """
            + values
            + """ }
          VALUES ?p { """
            + props
            + """ }
          ?m ?p ?o . ?o rdfs:label ?name . FILTER(LANG(?name) IN ("en","mul"))
        }""",
            cache,
        )
        for r in rows:
            m, p, o = map(URIRef, [r["m"], r["p"], r["o"]])
            if not re.fullmatch(r"Q\d+", str(o).split("/")[-1]):
                continue
            graph.add((m, p, o))
            if o not in labels or r["language"] == "en":
                labels[o] = r["name"]
            if p in (WDT.P57, WDT.P161, WDT.P725):
                graph.add((o, WDT.P31, WD.Q5))
        print("Credits", len(rows), "total triples", len(graph), flush=True)
    for node, label in labels.items():
        if not graph.value(node, RDFS.label):
            graph.add((node, RDFS.label, Literal(label, lang="en")))
    original = sorted(english)
    extra = sorted(international.keys() - english.keys())
    for ids in [*batches(original, 100), *batches(extra, 100)]:
        values = " ".join("wd:" + k for k in ids)
        rows = query(
            """SELECT ?m ?minutes WHERE {
           VALUES ?m { """
            + values
            + """ }
           ?m p:P2047 ?statement . ?statement a wikibase:BestRank ; psv:P2047 ?v .
           ?v wikibase:quantityAmount ?minutes ; wikibase:quantityUnit wd:Q7727 .
        }""",
            cache,
        )
        for r in rows:
            length = float(r["minutes"])
            if 1 <= length < 1000 and length.is_integer():
                graph.add((URIRef(r["m"]), WDT.P2047, Literal(int(length))))
    uncredited = [mid for mid in catalog if (WD[mid], WDT.P57, None) not in graph]
    if uncredited:
        raise ValueError(
            f"Missing directors for {len(uncredited)} films. Check the query results and label languages."
        )
    data = "\n".join(sorted(graph.serialize(format="nt").splitlines())) + "\n"
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_bytes(gzip.compress(data.encode(), mtime=0))
    print(len(catalog), "films", len(graph), "triples", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/wikidata"))
    parser.add_argument("--out", type=Path, default=Path("movieqa/data/films.nt.gz"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    build(args.cache, args.out)
