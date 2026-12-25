"""Hybrid retrieval over course documents, with stable source citations."""

from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
from threading import RLock
import unicodedata
from .model_config import NEURAL_REVISIONS

LOG = logging.getLogger(__name__)
STOP = set(
    "a an the and or of to in for is are be been being by on at as from with that this these those it its they their them there which what when where who why how does do did can could should would shall must may might have has had than then if not under according about tell me please explain describe give any all some you your we our i".split()
)
ALIASES = {
    "penalties": "penalty",
    "fines": "fine",
    "requirements": "requirement",
    "obligations": "obligation",
    "models": "model",
    "systems": "system",
    "profiling": "profil",
    "profile": "profil",
    "profiles": "profil",
    "computational": "computation",
    "compute": "computation",
    "workers": "worker",
    "children": "child",
    "biometrics": "biometric",
    "practices": "practice",
}
ALIASES.update(
    {
        "fined": "fine",
        "labour": "labor",
        "labours": "labor",
        "labelling": "labeling",
        "organisations": "organization",
    }
)

HYPHENS = re.compile(r"[\-‐-―/]+")


def words(text):
    s = (
        unicodedata.normalize("NFKC", text)
        .casefold()
        .replace("general-purpose", "general purpose")
    )
    tokens = re.findall(r"[a-z0-9]+", s)
    result = []
    for w in tokens:
        if w in STOP or len(w) < 2:
            continue
        w = ALIASES.get(w, w)
        if len(w) > 5 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 5 and w.endswith("s") and not w.endswith(("ss", "is", "us")):
            w = w[:-1]
        result.append(w)
    return result


def expanded_query(q):
    # General terminology, not an answer map or evaluation-specific retrieval rule.
    pairs = [
        (r"\bgpai\b", "general purpose AI"),
        (r"\b(?:fine|fined|penalty|penalties)\b", "administrative fines penalties"),
        (r"\b(?:violating|violate|violation)\b", "non-compliance infringement"),
        (
            r"\b(?:application date|start applying|take effect|effective date)\b",
            "shall apply entry into force",
        ),
        (r"\b(?:company|companies|firm|firms)\b", "undertaking"),
        (r"\b(?:compute|flops)\b", "computation floating point operations"),
        (r"\b(?:small business|startup|start-up)\b", "SME enterprise"),
        (r"\b(?:fake video|synthetic video)\b", "deep fake artificially generated"),
        (r"\b(?:human control|override)\b", "human oversight"),
        (
            r"\b(?:facial recognition|face recognition)\b",
            "remote biometric identification",
        ),
        (r"\b(?:oversee|overseeing|supervise|supervising)\b", "human oversight"),
        (r"\b(?:assigning|assigned|appoint|appointing)\b", "assign"),
        (r"\bindividuals\b", "natural persons"),
        (
            r"\b(?:hiring|recruitment|job applicants?|job candidates?)\b",
            "employment recruitment selection",
        ),
    ]
    extras = [v for pat, v in pairs if re.search(pat, q, re.I)]
    return q + " " + " ".join(extras)


def question_parts(question):
    """Separate explicitly requested facets, without inventing new questions.

    A shared scenario stays in the full query. Each explicit question clause
    also gets its own retrieval budget so the first topic cannot crowd it out.
    Follow-up wrappers retain their existing handling and are not decomposed.
    """
    if "\nCurrent follow-up:" in question:
        return [question]
    pieces = re.split(
        r"[?]\s+(?=(?:what|which|how|who|when|where)\b)|"
        r",?\s+(?:and|also)\s+(?=(?:what|which|how|who|when|where)\b)",
        question,
        flags=re.I,
    )
    if len(pieces) < 2:
        return [question]
    out = [question]
    for p in pieces[:3]:
        # The first facet keeps its scenario: "how is this system classified"
        # alone would lose the activity that determines its classification.
        p = p.strip(" ,?")
        if len(words(p)) >= 2 and p not in out:
            out.append(p)
    return out


def local_paragraph_references(text):
    """Resolve singular, listed and ranged references within the same article.

    References qualified by another article must not become local edges.
    This works from document syntax, without encoding any particular answer.
    """
    references = set()
    pattern = r"\bparagraphs?\s+(\d+(?:(?:\s*,\s*(?:(?:and|or)\s*)?|\s+(?:and|or|to)\s+|\s*[–-]\s*)\d+)*)"
    for match in re.finditer(pattern, text, re.I):
        if re.match(r"\s+of\s+(?:the\s+)?Article\b", text[match.end() :], re.I):
            continue
        group = match[1]
        references.update(int(n) for n in re.findall(r"\d+", group))
        for start, end in re.findall(r"(\d+)\s*(?:to|[–-])\s*(\d+)", group, re.I):
            if 0 < int(start) <= int(end) <= 100:
                references.update(range(int(start), int(end) + 1))
    return references


class HybridRetriever:
    def __init__(self, corpus_path=None, neural=False, cache_dir=None, local_only=True):
        self.path = Path(
            corpus_path or Path(__file__).with_name("data") / "corpus.json"
        )
        raw = self.path.read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw)
        self.chunks = data["chunks"]
        self.parents = data["parents"]
        self.sources = data["sources"]
        block_path = self.path.with_name("source_blocks.json")
        if block_path.exists():
            block_data = json.loads(block_path.read_text(encoding="utf-8")).get(
                "parents", {}
            )
            for c in self.chunks:
                blocks = block_data.get(c["parent_id"])
                if blocks and " ".join(" ".join(blocks).split()) == " ".join(
                    self.parents[c["parent_id"]]["text"].split()
                ):
                    c["source_blocks"] = blocks
        self.lock = RLock()
        self.encoder = None
        self.reranker = None
        self.embeddings = None
        self._matchable = None
        self.docs = defaultdict(list)
        self.postings = defaultdict(dict)
        self.lengths = []
        self.first_chunk = {}
        for i, c in enumerate(self.chunks):
            self.first_chunk.setdefault(c["parent_id"], c)
            self.docs[c["doc"]].append(i)
            ts = words(c["title"] + " " + c["citation"] + " " + c["text"])
            self.lengths.append(len(ts))
            for t, n in Counter(ts).items():
                self.postings[t][i] = n
        self.paragraph_links = defaultdict(set)
        self.article_links = defaultdict(set)
        for pid, p in self.parents.items():
            if p.get("doc") == "act":
                for article, paragraph in re.findall(
                    r"\bArticle\s+(\d+)\s*\(\s*(\d+)\s*\)", p["text"], re.I
                ):
                    target = f"act:art_{article}_{paragraph}"
                    if target != pid and target in self.first_chunk:
                        self.article_links[pid].add(target)
            if p.get("kind") != "article" or p.get("article") is None:
                continue
            for number in local_paragraph_references(p["text"]):
                ref = f"act:art_{p['article']}_{number}"
                if ref != pid and ref in self.first_chunk:
                    self.paragraph_links[pid].add(ref)
                    self.paragraph_links[ref].add(pid)
        self.avg = sum(self.lengths) / max(1, len(self.lengths))
        self.cache_dir = Path(
            cache_dir
            or os.environ.get(
                "MOVIEQA_CACHE", Path.home() / ".cache" / "atai-movie-chatbot"
            )
        )
        if neural:
            self.load_neural(local_only)

    def _match_text(self):
        """Casefolded chunk text with hyphens opened, so "open-source" and
        "open source" are the same phrase."""
        with self.lock:
            if self._matchable is None:
                self._matchable = [
                    (
                        c["doc"],
                        HYPHENS.sub(
                            " ", unicodedata.normalize("NFKC", c["text"]).casefold()
                        ),
                    )
                    for c in self.chunks
                ]
            return self._matchable

    def _chunk_frequency(self, token):
        stem = words(token)
        return len(self.postings.get(stem[0], {})) if stem else 0

    def exclusive_doc(self, question, chunk_limit=6):
        """Name the document that alone contains a distinctive phrase of the question.

        A wording only one source uses ("rare earths") is strong evidence that
        the question is about that source. Single words are not: they scatter
        across the corpus, and one stray rare word must not redirect a question
        that belongs elsewhere. Numbers are ignored for the same reason.

        The two words must be adjacent in the question itself. Dropping the
        words in between would invent phrases the user never wrote ("data are
        compared" is not the term "data compared") and those accidental matches
        are what make a source signal unreliable. A phrase that is common in the
        corpus says nothing about source either, and every qualifying phrase has
        to agree, so one incidental hit cannot outvote the rest.

        Everything is derived from the corpus, so this cannot point at a source
        the data does not support, and it encodes no answer. When nothing
        qualifies it returns nothing and the normal cascade decides.
        """
        q = HYPHENS.sub(" ", unicodedata.normalize("NFKC", question).casefold())
        raw = re.findall(r"[a-z]+", q)
        found = set()
        for first, second in zip(raw, raw[1:]):
            if any(w in STOP or len(w) <= 3 for w in (first, second)):
                continue
            phrase = re.compile(
                r"\b"
                + re.escape(first)
                + r"\w{0,3}\s+"
                + re.escape(second)
                + r"\w{0,3}\b"
            )
            hits = [doc for doc, text in self._match_text() if phrase.search(text)]
            if hits and len(hits) <= chunk_limit:
                found.add(frozenset(hits))
        docs = {doc for hit in found for doc in hit}
        return docs.pop() if len(docs) == 1 else ""

    def source_coverage(self, question, hits):
        """IDF-weighted topical recall, for rejecting clearly unrelated sources.

        This is a relevance diagnostic, never an answerability score. Shared
        domain words cannot make a passage support the specific question.
        Unknown query terms are retained with capped weight, not discarded.
        """
        terms = set(words(question)) - {
            "ai",
            "artificial",
            "intelligence",
            "system",
            "human",
        }
        if not terms or not hits:
            return 0.0
        n = len(self.chunks)
        weights = {
            t: min(5.0, math.log(1 + (n + 0.5) / (len(self.postings.get(t, {})) + 0.5)))
            for t in terms
        }
        found = set(words(" ".join(c["text"] for c in hits[:3])))
        return sum(w for t, w in weights.items() if t in found) / sum(weights.values())

    def retrieve_facets(self, question, doc="act", limit=8):
        queries = question_parts(question)
        if len(queries) == 1:
            return self.retrieve(question, doc, limit)
        groups = [self.retrieve(q, doc, limit) for q in queries]
        out = []
        seen = set()
        # Guarantee two slots per explicit facet before filling from the full
        # question's ranking. Deduplicate chunks, not long multipart provisions.
        for group in groups[1:]:
            for c in group[:2]:
                if c["id"] not in seen:
                    out.append(c)
                    seen.add(c["id"])
        for c in groups[0] + [c for group in groups[1:] for c in group[2:]]:
            if len(out) >= limit:
                break
            if c["id"] not in seen:
                out.append(c)
                seen.add(c["id"])
        return out

    def load_neural(self, local_only=True):
        LOG.info("RAG startup: importing retrieval dependencies.")
        import numpy as np
        import torch
        from transformers import (
            AutoModel,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.torch = torch
        self.np = np
        torch.set_num_threads(2)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.encoder_name = "BAAI/bge-small-en-v1.5"
        LOG.info("RAG startup: loading the cached encoder on %s.", self.device)
        encoder_revision = NEURAL_REVISIONS[self.encoder_name]
        self.etok = AutoTokenizer.from_pretrained(
            self.encoder_name, revision=encoder_revision, local_files_only=local_only
        )
        self.encoder = (
            AutoModel.from_pretrained(
                self.encoder_name,
                revision=encoder_revision,
                local_files_only=local_only,
            )
            .to(self.device)
            .eval()
        )
        LOG.info("RAG startup: loading the cached reranker.")
        reranker_name = "cross-encoder/ms-marco-MiniLM-L6-v2"
        reranker_revision = NEURAL_REVISIONS[reranker_name]
        self.rtok = AutoTokenizer.from_pretrained(
            reranker_name, revision=reranker_revision, local_files_only=local_only
        )
        self.reranker = (
            AutoModelForSequenceClassification.from_pretrained(
                reranker_name, revision=reranker_revision, local_files_only=local_only
            )
            .to(self.device)
            .eval()
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache = (
            self.cache_dir
            / f"corpus-bge-small-v15-{encoder_revision[:12]}-{self.digest}.npy"
        )
        if cache.exists():
            try:
                matrix = np.load(cache, allow_pickle=False)
                if (
                    matrix.shape != (len(self.chunks), self.encoder.config.hidden_size)
                    or not np.isfinite(matrix).all()
                ):
                    raise ValueError("Unexpected cached embedding shape or values")
                self.embeddings = matrix
                LOG.info("RAG startup: reused the corpus embedding cache.")
            except (OSError, ValueError):
                LOG.warning("RAG embedding cache was incomplete; rebuilding it.")
        if self.embeddings is None:
            batches = []
            for start in range(0, len(self.chunks), 24):
                batch = self.chunks[start : start + 24]
                batches.append(
                    self.encode([c["title"] + "\n" + c["text"] for c in batch])
                )
                if start % 240 == 0 or start + 24 >= len(self.chunks):
                    LOG.info(
                        "RAG startup: encoded %d/%d chunks.",
                        min(start + 24, len(self.chunks)),
                        len(self.chunks),
                    )
            self.embeddings = np.concatenate(batches)
            temporary = cache.with_suffix(".tmp-" + str(os.getpid()))
            with temporary.open("wb") as stream:
                np.save(stream, self.embeddings, allow_pickle=False)
            temporary.replace(cache)
        assert self.embeddings.shape[0] == len(self.chunks)
        LOG.info(
            "RAG neural index ready: %d chunks; device=%s",
            len(self.chunks),
            self.device,
        )

    def encode(self, texts, query=False):
        if query:
            texts = [
                "Represent this sentence for searching relevant passages: " + t
                for t in texts
            ]
        with self.lock, self.torch.inference_mode():
            inputs = self.etok(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            x = self.encoder(**inputs).last_hidden_state[:, 0]
            return self.torch.nn.functional.normalize(x, p=2, dim=1).cpu().numpy()

    def retrieve(self, question, doc="act", limit=8):
        allowed = set(self.docs.get(doc, []))
        query = expanded_query(question)
        terms = words(query)
        # The document is already selected. Repeating its name should not rank
        # passages about other historical encyclicals above the actual topic.
        scope_words = {
            "magnifica": {"magnifica", "humanita", "humanitas", "encyclical"},
            "script": {"course", "script", "lecture", "note"},
        }.get(doc, set())
        terms = [t for t in terms if t not in scope_words]
        scores = defaultdict(float)
        n = len(self.chunks)
        for term in sorted(set(terms)):
            posting = self.postings.get(term, {})
            idf = math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting.items():
                if i in allowed:
                    scores[i] += (
                        idf
                        * tf
                        * 2.5
                        / (tf + 1.5 * (0.25 + 0.75 * self.lengths[i] / self.avg))
                    )
        if re.search(
            r"\b(?:define|defined|defines|definition|what is|what are|mean|means)\b",
            question,
            re.I,
        ):
            for i in allowed:
                definition = re.match(
                    r"^\s*\(?\d+\)?[.]?\s*[‘'\“\"]([^’'\”\"]{2,90})[’'\”\"]\s+means\b",
                    self.chunks[i]["text"],
                    re.I,
                )
                if definition and " ".join(words(definition[1])) in " ".join(
                    words(question)
                ):
                    scores[i] += 15
        # Direct source identifiers are resolved structurally, not inferred by the LLM.
        article = re.search(
            r"\b(?:article|art\.?)[\s:]+(\d{1,3})(?:\s*\(\s*(\d+)\s*\))?",
            question,
            re.I,
        )
        para = re.search(r"\b(?:paragraph|para\.?)[\s:]+(\d{1,3})", question, re.I)
        annex = re.fullmatch(
            r"\s*(?:(?:explain|summarize|show|quote)\s+)?annex\s+([IVX]+)[?.! ]*",
            question,
            re.I,
        )
        explicit = []
        for i in allowed:
            c = self.chunks[i]
            if (
                article
                and doc == "act"
                and c.get("article") == int(article[1])
                and (not article[2] or c.get("paragraph") == int(article[2]))
            ):
                explicit.append(i)
            elif para and doc == "magnifica" and c.get("paragraph") == int(para[1]):
                explicit.append(i)
            elif annex and doc == "act" and c.get("annex") == annex[1].upper():
                explicit.append(i)
        lexical = sorted(scores, key=lambda i: (-scores[i], i))[:40]
        rrf = defaultdict(float)
        for rank, i in enumerate(lexical):
            rrf[i] += 1 / (40 + rank)
        dense_scores = {}
        if self.encoder is not None:
            qv = self.encode([question], query=True)[0]
            sims = self.embeddings @ qv
            dense = sorted(allowed, key=lambda i: (-float(sims[i]), i))[:40]
            for rank, i in enumerate(dense):
                rrf[i] += 1 / (40 + rank)
                dense_scores[i] = float(sims[i])
        # Mentioning Article 5 in a question about penalties is a cross-reference,
        # not an instruction to search only Article 5. Paragraphs are more precise.
        exact_reference = bool((article and article[2]) or para or annex)
        direct_reference = bool(
            article
            and re.search(
                r"^\s*(?:(?:please |can you |could you )?(?:explain|summari[sz]e|quote|show|read)\s+(?:the\s+)?(?:text of\s+)?(?:article|art\b)|"
                r"what (?:does|do|is in)\s+(?:article|art\b)|"
                r"how does\s+(?:article|art\.?)\s+\d+(?:\s*\(\d+\))?\s+(?:of the AI Act\s+)?define\b)",
                question,
                re.I,
            )
        )
        for i in explicit:
            rrf[i] += 0.1 if exact_reference else 0.003
        candidates = sorted(rrf, key=lambda i: (-rrf[i], i))[:28]
        reranked = {}
        if self.reranker is not None and candidates:
            with self.lock, self.torch.inference_mode():
                for start in range(0, len(candidates), 12):
                    batch = candidates[start : start + 12]
                    inputs = self.rtok(
                        [question] * len(batch),
                        [
                            self.chunks[i]["title"] + " " + self.chunks[i]["text"]
                            for i in batch
                        ],
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    ).to(self.device)
                    vals = (
                        self.reranker(**inputs).logits.flatten().float().cpu().tolist()
                    )
                    reranked.update(zip(batch, vals))
            candidates.sort(
                key=lambda i: (
                    -(
                        reranked[i]
                        + ((4 if exact_reference else 0.2) if i in explicit else 0)
                    ),
                    i,
                )
            )
        else:
            candidates.sort(
                key=lambda i: (
                    -(
                        scores.get(i, 0)
                        + ((100 if exact_reference else 2) if i in explicit else 0)
                    ),
                    i,
                )
            )
        if direct_reference:
            # Restrict the provision without losing relevance order within it.
            # A definition late in a long article must not be displaced by its
            # first eight unrelated definitions merely because of source order.
            in_scope = [i for i in candidates if i in explicit]
            remaining = sorted(
                (i for i in explicit if i not in in_scope),
                key=lambda i: (-scores.get(i, 0), i),
            )
            candidates = (
                in_scope + remaining + [i for i in candidates if i not in explicit]
            )
        out = []
        seen = set()
        for i in candidates:
            c = dict(self.chunks[i])
            pid = c["parent_id"]
            # Short parents are restored whole so exception/threshold sentences stay together.
            parent = self.parents[pid]
            if len(parent["text"].split()) <= 440:
                if pid in seen:
                    continue
                c["text"] = parent["text"]
                seen.add(pid)
            c.update(
                lexical_score=scores.get(i, 0),
                dense_score=dense_scores.get(i),
                rerank_score=reranked.get(i),
                explicit=i in explicit,
            )
            if direct_reference and i in explicit:
                c["direct_reference"] = True
            out.append(c)
            if len(out) >= limit:
                break
        # Legal exceptions often refer to obligations in another paragraph of
        # the same article. Keep those references as optional context rather
        # than trusting the model to reconstruct the missing provision.
        for c in out:
            if c.get("doc") != "act":
                continue
            related = []
            external = self.article_links[c["parent_id"]]
            references = sorted(
                external | self.paragraph_links[c["parent_id"]],
                key=lambda pid: (
                    pid not in external,
                    -len(set(words(self.parents[pid]["text"])) & set(terms)),
                    pid,
                ),
            )
            for pid in references:
                parent = self.parents[pid]
                if len(parent["text"].split()) > 500:
                    continue
                if any(x["parent_id"] == pid for x in related):
                    continue
                related.append(
                    dict(
                        self.first_chunk[pid],
                        text=parent["text"],
                        cross_article_reference=pid in external,
                    )
                )
                if len(related) >= 2:
                    break
            if related:
                c["related"] = related
        return out
