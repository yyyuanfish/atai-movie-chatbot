# MovieQA

[![Tests](https://github.com/yyyuanfish/atai-movie-chatbot/actions/workflows/tests.yml/badge.svg)](https://github.com/yyyuanfish/atai-movie-chatbot/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Data included](https://img.shields.io/badge/Wikidata-snapshot%20included-62618B)

An English movie chatbot that shows its work. Ask who scored a film, narrow a recommendation over several turns, or inspect the passage behind an answer about AI ethics. The standard setup runs on your CPU with a local film graph and a short collection of original reading notes.

![MovieQA home screen with four starting questions and a searchable film collection](docs/movieqa.png)

## Run it

You need **Python 3.10 or newer** with `venv` and `pip`. Python 3.12 is a good default. You can also [download the ZIP](https://github.com/yyyuanfish/atai-movie-chatbot/archive/refs/heads/main.zip) and run the last command inside the extracted folder.

```bash
git clone https://github.com/yyyuanfish/atai-movie-chatbot.git
cd atai-movie-chatbot
python3 run.py
```

Open **[http://127.0.0.1:8765](http://127.0.0.1:8765)**. On Windows, use `py -3 run.py`. Press Ctrl+C in the terminal to stop the server.

The launcher creates `.venv` in this checkout and installs [three Python dependencies](requirements.txt) on the first run. That step needs an internet connection. The graph, interface and reading notes are in the repository. Subsequent runs work offline, with no login, API key, model download or GPU. Use `python3 run.py --port 9000` if the default port is busy.

### Prefer the terminal?

```bash
python3 run.py -q "Who directed Arrival?"
python3 run.py --cli
```

The first command prints `[FACTUAL] Denis Villeneuve directed Arrival.` The second keeps a conversation open. Type `/new` to clear the context or `/quit` to leave.

## Try it

| Try this | What to look for |
| --- | --- |
| Who composed the music for Interstellar? | Open **View SPARQL** to see the actual graph query. |
| Recommend three science fiction movies from the 2010s. | Follow up with **Only those under two hours.** The earlier genre and decade still apply. |
| What is the plot of Spirited Away? | Read a short, spoiler-light story note. Ask about the ending explicitly for spoilers. |
| What is human oversight? | Follow with **Can you quote the source?** and compare the exact passage with the cited note. |

**Browse films** filters the local collection by title or year. Choose a result to draft a question, then edit it before sending. When two films have the same title, include the year. Start **New chat** to explore a different set of preferences.

## How it works

```mermaid
flowchart LR
    U[Browser, CLI or Speakeasy] --> G[Scope and safety checks]
    G --> F[Entity and relation linking]
    G --> R[Conversation state]
    G --> D[Document retrieval]
    G --> N[Story questions]
    F --> S[SPARQL]
    S --> K[(Local RDF graph)]
    R --> K
    D --> V[Evidence validation]
    N --> P[Plot notes or optional local model]
```

- **Film facts** use title matching, relation patterns and RDFLib. The graph supplies the answer values. The browser exposes the generated query.
- **Recommendations** track preferences per chat, exclude watched films and rank candidates by shared features. When constraints conflict, the bot can ask which one to relax.
- **Document questions** use lexical retrieval and passage extraction by default. Source IDs and quotes are checked against the retrieved passages. An optional local model can draft and review answers.
- **Story questions** use six original summaries and separate ending notes. Questions outside this small set need the optional generation server for broader coverage.

The included [Wikidata snapshot](docs/DATA.md) covers a selection of films from 1930 through 2025. Missing credits, alternate versions and ambiguous names can affect answers. The ten AI field notes illustrate citation handling. They do not contain the course readings or provide legal guidance.

## Explore the code

| Area | Start here |
| --- | --- |
| Entry points and local HTTP server | [app.py](movieqa/app.py), [web.py](movieqa/web.py), [static](movieqa/static) |
| Routing and guardrails | [final_assistant.py](movieqa/final_assistant.py), [guardrails.py](movieqa/guardrails.py) |
| Entity linking and query planning | [engine.py](movieqa/engine.py), [entities.py](movieqa/entities.py), [sparql.py](movieqa/sparql.py) |
| Preference tracking and ranking | [recommendations.py](movieqa/recommendations.py), [recommendation_policy.py](movieqa/recommendation_policy.py) |
| Evidence and optional models | [rag_retrieval.py](movieqa/rag_retrieval.py), [rag.py](movieqa/rag.py), [llm.py](movieqa/llm.py) |
| Data preparation | [tools](tools), [data notes](docs/DATA.md) |

See [Advanced setup](docs/SETUP.md) for a custom RDF graph, the document builder, spaCy, DeBERTa, BGE, reranking, local generation and the Speakeasy adapter.

## Develop and test

In a Python environment of your choice, run these commands from the repository root.

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python -m movieqa --cli
```

Most tests use fictional films and deliberately invented facts to catch hardcoded answers. [Integration tests](tests/test_public_app.py) also check the bundled graph, multi-turn filtering, citation fidelity, session isolation and the local HTTP interface. CI installs a wheel and runs a smoke test outside the checkout. These are software tests. They do not measure an official course evaluation score.

## Project background

This is [@yyyuanfish](https://github.com/yyyuanfish)'s independently packaged edition of **WhiteSkippingRope**, originally built by a two-person team for Advanced Topics in AI at the University of Zurich. This edition adds a standalone launcher, browser interface, portable data and local integration tests. It leaves out private course material, credentials and evaluation transcripts.

Other student projects that informed the presentation and setup include [theoliver7](https://github.com/theoliver7/uzh-advanced-topics-in-ai), [yyLeaves](https://github.com/yyLeaves/ATAI-chatbot) and [wallacees12](https://github.com/wallacees12/Chatbot_ATAI). The film data comes from [Wikidata](https://www.wikidata.org/wiki/Wikidata:Licensing). See [data provenance and reuse](docs/DATA.md) for scope and attribution.
