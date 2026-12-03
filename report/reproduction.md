# Goodreads History & Biography reproduction

The rebuild used CPython 3.14.6 on Windows x64 with the packages in
[requirements-lock.txt](../requirements-lock.txt). The
[rebuild commands](../README.md#rebuild-from-the-original-goodreads-dataset)
use the report's sampling defaults and per-user 80/20 split with seed 42.

## Input fingerprints

These fingerprints identify the compressed archives from the
[UCSD Goodreads Book Graph](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html#datasets).

| Archive | Bytes | SHA-256 |
|---|---:|---|
| `goodreads_books_history_biography.json.gz` | 324,551,108 | `fae131a2e73595fb7b4d219a84cf1d018e14c47987a5937b8fce2e3845ab236c` |
| `goodreads_interactions_history_biography.json.gz` | 1,670,226,106 | `c08c7ebe477807556d4f92b75ba146916f2ae49e3ed269e3966fd9ca4ce517ca` |
| `goodreads_reviews_history_biography.json.gz` | 754,060,258 | `72f82bfb0af8f37c84c616bae045812255ef64866f65a3ea106a02916a489435` |

## Rebuild results

The same 600 readers are eligible under both protocols. Preparation found
761,215 distinct readers in the raw interactions. The sampled 5,000 editions
represent 4,601 distinct catalogue entries after grouping. The 48,000
sampled edition interactions reduce to 47,954 work interactions, with
38,354 training positives and 9,600 held-out positives. The corpus uses
20,000 TF-IDF features, and the review sample contains 15,224 records.

| Protocol and model | Precision@5 | Recall@5 | MAP@5 |
|---|---:|---:|---:|
| Edition TF-IDF | 0.1630 | 0.0509 | 0.1053 |
| Edition popularity | 0.0180 | 0.0056 | 0.0091 |
| Work TF-IDF | 0.1897 | 0.0593 | 0.1267 |
| Work popularity | 0.0187 | 0.0058 | 0.0095 |

| Work-level model | Recall@10 | Recall@20 | Recall@50 |
|---|---:|---:|---:|
| TF-IDF | 0.0967 | 0.1471 | 0.2355 |
| Popularity | 0.0125 | 0.0251 | 0.0521 |

Both runs use the same status-shelf filtering and hold out 16 positives
per reader. The edition model used 1,068 of 3,000 top-five slots for
alternate editions of works already in the observed history. These slots
affected 363 readers, and two of the alternate editions were counted as
held-out edition hits. Work grouping changes the catalogue, candidate
sets, and held-out labels together. The work-level run had 248 readers
with zero top-five hits.

The clean submission run measured a median warm request of 3.18 ms over
30 runs on the Windows test machine. It covers profile construction,
ranking, and explanation selection. Timing depends on the machine and
system load. The missing-metadata counts, work-level ablation, and sample
rankings appear in the [rebuilt report](../report.pdf).

## Submission audit

Starting with empty output directories, the three project scripts
regenerated the prepared JSONL files and evaluation CSVs byte-for-byte.
The rebuilt PDF's nine tables were checked against the resulting data and
model. The training console rows match Table IV. Figure 3 was captured
from the saved model from that run, and its five similarity scores were
checked against the live GUI. Table VII reports the held-out evaluation
for the same reader.

## Local outputs

| Output | Bytes |
|---|---:|
| data/processed/ | 26,704,976 |
| artifacts/model.joblib | 19,115,423 |

Git ignores the raw inputs, processed records, and fitted Goodreads model.
The report source, generated tables, and figures are available for compiling
the paper without rebuilding the model.
