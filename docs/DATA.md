# Data and attribution

## Film graph

The offline snapshot in [films.nt.gz](../movieqa/data/films.nt.gz) was generated from structured statements and labels supplied by [Wikidata](https://www.wikidata.org/). Wikidata makes its structured data available under [CC0](https://www.wikidata.org/wiki/Wikidata:Licensing). The snapshot contains metadata, with no posters, film footage or copied reviews.

| Snapshot | Coverage |
| --- | ---: |
| Films | 1,693 |
| RDF triples | 97,955 |
| Films with at least one director | 1,693 |
| Films with a duration in minutes | 1,575 |
| Films with a genre | 1,603 |
| Release years | 1930–2025 |

The [builder](../tools/build_graph.py) uses a curated list of directors to discover films via the Wikidata Query Service. The English Wikipedia article identifiers in the seed list disambiguate directors. We keep items with a film type or subclass, an IMDb title identifier, a release date in range and an English or shared international label. The selection favors the filmmakers in that list. It includes short films as well as features. It is a teaching collection, so counts and inverse queries refer only to this snapshot.

For a compact graph, the builder normalizes films to the film type, indexes credited directors and cast as people for name matching, and uses the earliest release year in range. It chooses English labels first, falling back to shared multilingual labels. Durations come from best-rank statements in minutes. Multiple versions can have different lengths. Missing properties stay unknown. IMDb IDs are identifier values from Wikidata. No IMDb dump is needed.

| Graph field | Wikidata properties |
| --- | --- |
| Type, title, release year, runtime, IMDb identifier | P31, rdfs:label, P577, P2047, P345 |
| Direction, writing, music, cast, voice roles | P57, P58, P86, P161, P725 |
| Producers, studios, distribution | P162, P272, P750 |
| Cinematography, editing, costumes | P344, P1040, P2515 |
| Genre, country, original language, locations | P136, P495, P364, P915 |
| Awards, nominations, source works | P166, P1411, P144 |

### Refresh a separate copy

With the package installed, run the following from the checkout. The first command is a network operation. The other commands run locally.

```bash
python tools/build_graph.py --out private/films.nt.gz
python -m movieqa --graph private/films.nt.gz -q "Who directed Arrival?"
python -m movieqa --graph private/films.nt.gz
```

The builder caches responses in `.cache/wikidata` and honors rate limits. If a request fails, rerun the same command to reuse finished batches. Use `--cache .cache/refresh` for a separate fetch. A future build can differ as Wikidata changes. Keep the bundled file for reproducible examples.

## Text and code

The [story notes](../movieqa/movie_plots.json) are short summaries written for this edition. The [AI field notes](../movieqa/data/corpus.json) are original illustrative passages. Neither file contains course evaluation transcripts or answer keys.

The WhiteSkippingRope team developed the original assistant for the University of Zurich course. This edition packages it for local use. The CC0 dedication for Wikidata applies to its structured data. No separate open-source license is granted here for the team code. Third-party libraries, models and any course resources you supply retain their own terms.
