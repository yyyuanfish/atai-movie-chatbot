"""Shared configuration for the browser, CLI, and optional Speakeasy adapter."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import os
import sys
from urllib.parse import urlsplit
from uuid import uuid4

from .engine import FactualMovieQA
from .final_assistant import FinalAssistant, FinalGuardrails
from .llm import OpenWeightLLM
from .rag import DocumentAssistant, EvidenceLLM
from .rag_retrieval import HybridRetriever, words
from .sparql import load_graph

GRAPH = Path(__file__).with_name("data") / "films.nt.gz"


class PassageReader:
    """Return a short passage verbatim or abstain when the match is weak."""

    def generate(self, question, evidence):
        unknown = {"answerable": False, "reason": "source_lacks_answer"}
        query = set(words(question)) - {
            "ai",
            "meaning",
            "mean",
            "define",
            "example",
            "explain",
            "important",
        }
        if not query:
            return unknown
        matches = []
        for item in evidence:
            title = set(words(item["title"]))
            body = set(words(item["text"]))
            support = query & (title | body)
            if len(support) / len(query) < 0.6 or not support & title:
                continue
            if any(word.isdigit() and word not in support for word in query):
                continue
            if len(item["text"]) > 550:
                continue
            score = (len(support), len(title & query) / max(1, len(title)))
            matches.append((score, item))
        if not matches:
            return unknown
        best = max(matches, key=lambda match: match[0])[1]
        return {
            "answerable": True,
            "answer": best["text"],
            "evidence": [{"id": best["id"], "quote": best["text"]}],
        }


def configure(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--web", action="store_true", help="serve the local web app (default)"
    )
    mode.add_argument("--question", "-q", help="ask one question and exit")
    mode.add_argument(
        "--cli", action="store_true", help="have a conversation in your terminal"
    )
    mode.add_argument(
        "--speakeasy", action="store_true", help="connect using the optional course SDK"
    )
    parser.add_argument(
        "--port", type=int, default=8765, help="loopback port for the browser app"
    )
    parser.add_argument(
        "--graph",
        type=Path,
        default=GRAPH,
        help="local N-Triples, gzipped N-Triples, or Turtle file",
    )
    parser.add_argument(
        "--corpus", type=Path, help="path to an alternative document index"
    )
    parser.add_argument(
        "--entity-backend", choices=("rules", "ruler", "hybrid"), default="rules"
    )
    parser.add_argument(
        "--neural",
        action="store_true",
        help="load pre-cached classifiers and retrieval models",
    )
    parser.add_argument("--endpoint", help="optional local chat completions endpoint")
    parser.add_argument(
        "--model", default="local-qwen", help="model name expected by the local server"
    )
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("Choose a valid port number between 0 and 65535.")
    if args.endpoint:
        url = urlsplit(args.endpoint)
        if (
            url.scheme not in {"http", "https"}
            or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or url.username
        ):
            parser.error(
                "Use a loopback URL such as http://127.0.0.1:8080/v1/chat/completions."
            )
    if args.speakeasy:
        if not all(os.environ.get(k) for k in ("BOT_USERNAME", "BOT_PASSWORD")):
            parser.error("Set BOT_USERNAME and BOT_PASSWORD before using Speakeasy.")
        if importlib.util.find_spec("speakeasypy") is None:
            parser.error("Install the Speakeasy SDK in this environment first.")
    return args


def create_assistant(args):
    qa = FactualMovieQA(
        load_graph(args.graph), entity_backend=args.entity_backend, allow_raw=False
    )
    guardrails = FinalGuardrails(qa, use_model=args.neural)
    llm = OpenWeightLLM(endpoint=args.endpoint, use_model=bool(args.endpoint))
    llm.model = args.model
    reader = (
        EvidenceLLM(args.endpoint, model=args.model)
        if args.endpoint
        else PassageReader()
    )
    documents = DocumentAssistant(
        HybridRetriever(corpus_path=args.corpus, neural=args.neural), reader
    )
    return FinalAssistant(qa, guardrails, llm, documents)


def interactive(assistant):
    print("MovieQA   /new starts a fresh chat.   /quit exits.")
    session = uuid4().hex
    while True:
        try:
            question = input("You › ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question in {"/quit", "/exit"}:
            break
        if question == "/new":
            session = uuid4().hex
            print("New chat")
        elif question:
            print(assistant.answer(question, session))


def main(argv=None):
    args = configure(argv)
    try:
        assistant = create_assistant(args)
        if args.question is not None:
            print(assistant.answer(args.question))
        elif args.cli:
            interactive(assistant)
        elif args.speakeasy:
            from .final_transport import FinalAgent

            FinalAgent(
                assistant, os.environ["BOT_USERNAME"], os.environ["BOT_PASSWORD"]
            ).listen()
        else:
            from .web import serve

            serve(
                assistant,
                args.port,
                custom_graph=args.graph != GRAPH,
                custom_docs=bool(args.corpus),
            )
    except (OSError, RuntimeError, ImportError, ValueError) as exc:
        if args.speakeasy:
            print(
                "Cannot start Speakeasy. Check the SDK, credentials and server connection.",
                file=sys.stderr,
            )
        else:
            print(f"Could not start MovieQA: {exc}", file=sys.stderr)
        return 1
    return 0
