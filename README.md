# Matchday | World Cup sentiment

Turn English match commentary into a local, time-windowed report. Track how the mix of positive, neutral and negative posts changes by team. Select a window size and supply your own aliases for other tournaments or players.

## Try it

Use Python 3.13 or 3.14. The first run downloads the pinned English [TweetEval sentiment dataset](https://github.com/cardiffnlp/tweeteval) to .cache and checks its hashes. Later runs reuse those files. Each run fits the classifier locally.

```sh
python -m pip install -r requirements.txt
python -m unittest
python sentiment.py
python matchday.py example.ndjson --minutes 10
```

Open `.cache/report/report.html` and inspect `summary.json` beside it. The short example is fictional. For your own authorized data, use CSV or one JSON object per line with a text field and created_at in ISO format with a timezone. An optional `--aliases teams.json` accepts an object mapping each display name to a list of phrases.

Posts are ordered by UTC time. Mentions and URLs are stripped, conventional RT reposts excluded and repeated normalized text counted once. Multi-team posts stay in a separate bucket. A mention indicates context and does not prove that the author supports or criticizes that team. The report omits handles, identifiers and raw text. Net sentiment is (positive − negative) / count.

## When did the tone change?

The HTML report shows the five largest changes in net sentiment between consecutive windows for a single team. The JSON contains all eligible pairs. Each window must have at least five unique posts by default. Change the threshold with `--minimum 20` for larger feeds. A gap in commentary breaks a comparison, and posts mentioning several teams never enter a team’s ranking. A change can range from −2 to +2. The ranking describes shifts in the comments and cannot identify which match event caused them.

## How good is the classifier?

[Reproduce the scores](sentiment.py) · [Confusion matrices](metrics.json) · [Pinned sources](sources.json)

TF-IDF word unigrams and bigrams feed a class-balanced linear SVM. The training vocabulary is frozen before validation. Normalized duplicates are removed within and across splits in train → validation → test order. Validation macro recall selected C = 0.1. There are 45,574 training posts, 2,000 validation posts and 12,280 unique test posts after filtering.

| Method | Accuracy | Macro recall | Macro F1 |
|---|---:|---:|---:|
| Training majority | 48.32% | 33.33% | .2172 |
| Linear SVM | 60.72% | 60.77% | .5981 |

This measures **general English tweet sentiment** on a deduplicated subset. It does not measure performance on World Cup commentary. Football slang, sarcasm, translation and ambiguous team mentions need a separately labeled match sample. Small time windows can be noisy. The sample report is a demonstration only.

Dataset credits include [TweetEval](https://aclanthology.org/2020.findings-emnlp.148/) and the [SemEval 2017 sentiment task](https://aclanthology.org/S17-2088/). The repository contains no downloaded post corpus.
