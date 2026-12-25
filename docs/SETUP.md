# Advanced setup

The [quick start](../README.md#run-it) needs none of these extras. Each section below assumes you are in the repository root, using Python 3.10+ in a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m movieqa --help
```

In PowerShell, use `.venv\Scripts\Activate.ps1` for the activation step. If you already ran `run.py`, activate the environment it created.

## Use MovieQA from Python

```python
from movieqa.app import configure, create_assistant

bot = create_assistant(configure([]))
reply = bot.respond("Who directed Arrival?", session_id="demo")
print(reply.text)
print(reply.qa["query"])

print(bot.answer("Recommend science fiction films.", session_id="second"))
print(bot.answer("The 2010s.", session_id="second"))
```

Build the assistant once. Give each conversation its own session ID. The in-memory history ends with the process. The HTTP app binds to the loopback interface and serves a local demo. It has no authentication or public hosting configuration.

## Bring your own graph

```bash
python -m movieqa --graph private/graph.nt --cli
```

Use trusted local N-Triples, gzipped N-Triples or Turtle. The index recognizes Wikidata entity URIs, English RDF labels and direct properties. See [the data notes](DATA.md) for the schema. The assistant disables raw user-supplied SPARQL in the chat interfaces. The lower-level QA service also supports read-only local query experiments for trusted callers.

## Change the documents

For a small collection, use [corpus.json](../movieqa/data/corpus.json) as a template. Keep one parent per passage, one or more chunks with a matching `parent_id`, and a unique chunk ID. Each passage needs a title, source key, citation and text. The sample uses the `script` source slot for original notes. The offline reader returns short passages when the question overlaps the topic and text. It abstains on weak matches or passages over 550 characters.

```bash
python -m movieqa --corpus private/corpus.json --cli
```

For the course-style retrieval pipeline, place your own permitted copies of the [EU AI Act HTML](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=OJ:L_202401689) and [Magnifica Humanitas HTML](https://www.vatican.va/content/leo-xiv/en/encyclicals/documents/20260515-magnifica-humanitas.html) at `private/raw/ai_act.html` and `private/raw/magnifica_humanitas.html`. The builder expects the page structures of these specific editions. Add `--script private/notes.pdf` to the first builder command to index an optional PDF.

```bash
python -m pip install -e ".[documents]"
python tools/build_rag_corpus.py --raw private/raw --output private/corpus.json
python tools/build_source_blocks.py --html private/raw/ai_act.html --corpus private/corpus.json --output private/source_blocks.json
```

The source-block builder is optional. It preserves boundaries between subparagraphs. Use the generation endpoint below with longer documents. Keep personal copies and the resulting indexes under the ignored `private/` directory.

## Add a local language model

Start your own local chat-completions server with an instruction-tuned model that supports JSON responses. Pass the model name advertised by that server. A Qwen model served by llama.cpp is one possible configuration.

```bash
python -m movieqa --endpoint http://127.0.0.1:8080/v1/chat/completions --model local-qwen
```

This option lets the server phrase verified facts, interpret preferences, handle open-ended film questions and draft cited document answers. Only loopback endpoints are accepted. Messages and retrieved text may reach the configured server. Use a server you trust and check its logging policy. A matching citation verifies that a passage exists. It cannot guarantee every interpretation of the passage.

## Add neural retrieval and classification

```bash
python -m pip install -e ".[neural]"
python tools/cache_models.py
python -m movieqa --neural
```

The cache step needs network access and additional disk space. It fetches the [pinned revisions](../movieqa/model_config.py) of the DeBERTa zero-shot classifier, BGE-small English encoder and MS MARCO MiniLM reranker. Inference loads the cached weights locally. Embeddings are cached under `~/.cache/atai-movie-chatbot`. Set `MOVIEQA_CACHE` to change that path. The language-model endpoint is independent of this flag.

## Add spaCy entity proposals

```bash
python -m pip install -e ".[ner]"
python -m spacy download en_core_web_md
python -m movieqa --entity-backend hybrid
```

The default `rules` backend uses the graph lexicon. The optional `ruler` backend uses spaCy with graph-derived patterns. The `hybrid` backend adds trained NER. All three link names against the graph.

## Speakeasy

If you have course access, install the compatible `speakeasypy` SDK supplied by the course in this environment. Set `BOT_USERNAME` and `BOT_PASSWORD` in the environment using your usual secret manager. Run the following command only when you intend to connect the bot to the course service.

```bash
python -m movieqa --speakeasy
```

The adapter handles room-specific ordering, bounded concurrency and long replies. Set `MOVIEQA_TRACE_FILE` only if recording is appropriate. A trace can contain room IDs and complete conversations. Keep it private. Credentials, the SDK, course accounts, weights and private data are outside this repository.

## Troubleshooting

- If creating the virtual environment fails, check that your Python distribution includes `venv` and `ensurepip`. Some Linux distributions package them separately.
- If your checkout was moved with an old virtual environment, rename `.venv` and rerun the launcher so Python can build one at the new location.
- If a title is missing, look for it in **Browse films**. Quoting a title can help distinguish it from phrases in the question.
- If a model cache is missing, omit the corresponding flag to use the standard offline paths.
