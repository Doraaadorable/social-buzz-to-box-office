# Data

## Original sources

| Source | Link | Licence / terms (as stated by the source) | Snapshot |
|---|---|---|---|
| Letterboxd ratings and film signals | [titouann/letterboxd-140M-movies-ratings-2026](https://huggingface.co/datasets/titouann/letterboxd-140M-movies-ratings-2026) | CC BY-NC 4.0 (attribution, non-commercial) | August 2026 |
| Letterboxd most-liked reviews | [pkchwy/letterboxd-all-movie-data](https://huggingface.co/datasets/pkchwy/letterboxd-all-movie-data) | MIT | as downloaded in 2026 |
| Reddit-Movie corpus (He et al., 2023; built from the Pushshift Reddit dump) | [ZhankuiHe/reddit_movie_raw](https://huggingface.co/datasets/ZhankuiHe/reddit_movie_raw) | no licence stated on the dataset card; Reddit content is subject to Reddit's terms | June 2018 – December 2022 |
| YouTube trailer comments (hand-labelled) | [finkztah/youtube_trailer_comment_sentiment](https://huggingface.co/datasets/finkztah/youtube_trailer_comment_sentiment) | no licence stated on the dataset card; YouTube content is subject to YouTube's terms | 2024 trailers |
| TMDB movies, credits and posters | [NdeyeAidaNdour/tmdb-movies-2000-2026](https://huggingface.co/datasets/NdeyeAidaNdour/tmdb-movies-2000-2026); posters from image.tmdb.org | TMDB API terms of use | 2000–2026 releases |

This product uses the TMDB API but is not endorsed or certified by TMDB. Usernames and account ids were removed from every file here.

## Files in this folder

| File | Contains original text? | Derived from | Description |
|---|---|---|---|
| `film_level_dataset.csv` | no (titles only) | TMDB, Letterboxd, posters, reviews | one row per film (3,367); outcome, studio facts, star-network, poster, Letterboxd, review-text, aspect (`asp_*`) and co-audience features; the input for the models |
| `lb_reviews_scored.csv` | **yes** – Letterboxd review text | Letterboxd reviews (MIT) | 27,965 reviews with VADER and RoBERTa sentiment scores |
| `reddit_release_window.csv` | **yes** – the sentence around each mention, movie ids masked | Reddit-Movie corpus | 8,868 mentions of panel films from 60 days before to 120 days after release |
| `yt_trailer_comments_scored.csv` | **yes** – comment text | YouTube trailer comments | 6,962 labelled comments with VADER, DistilBERT-SST2 and RoBERTa scores |
| `review_sentences_aspects.csv` | **yes** – Letterboxd review sentences | Letterboxd reviews (MIT) | 42,117 English review sentences with predicted aspect, confidence and RoBERTa sentiment |
| `aspect_labels.csv` | **yes** – Letterboxd review sentences | Letterboxd reviews (MIT); labels generated here | 987 labelled sentences: final primary/secondary aspect, the LLM first-pass label, `label_source` (`llm` or `human`) |
| `reddit_features.csv` | no | Reddit-Movie corpus | per-film share of voice and sentiment before and after release (650 films) |
| `coaudience_network_edges.csv` | no | Letterboxd ratings (CC BY-NC 4.0) | film–film edges weighted by audience overlap (42,714) |
| `lda_topics.csv`, `lda_tuning.csv` | no | generated | LDA topic words, NPMI coherence and the k-selection grid |
| `sentiment_benchmark.csv`, `model_results.csv`, `model_results_gross.csv`, `model_results_aspects.csv`, `aspect_classifier_results.csv`, `model_results_further_checks.csv` | no | generated | sentiment-model benchmark, model scores by feature block, aspect-feature test, aspect-classifier comparison, and further checks (sentiment baseline, neural network, text models) |

The files marked **yes** redistribute user-written text. Because two of their sources state no licence, check the original terms before reusing them, and remove these files if a source does not allow redistribution; every model result can be reproduced without them from `film_level_dataset.csv`.

Variables, sample definition and cleaning steps: [`docs/data_description.docx`](../docs/data_description.docx).
