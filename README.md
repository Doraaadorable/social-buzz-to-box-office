# From Social Buzz to Box Office

**Can social signals improve cinema programming decisions?**

We predict which of 3,367 theatrical releases earn at least 2.5 times their production budget. Models that use only pre-release information reach a test ROC-AUC of **0.71**. Adding Letterboxd signals from a 2026 snapshot raises this to **0.84**, but these signals postdate the theatrical run. Pre-release Reddit activity adds little. Review sentiment alone predicts hits at close to chance (0.54), and the review text itself reaches 0.64.

[Notebook](code/buzz_to_box_office.ipynb) · [Report (PDF)](docs/report.pdf) · [Slides (PDF)](docs/slides.pdf) · [Reproduce the results](#reproduce-the-results) · [Data and sources](data/README.md)

![Test ROC-AUC by feature block: pre-release blocks reach 0.69-0.71, the retrospective Letterboxd blocks reach 0.79-0.84](figures/fig_headline_auc.png)

## Motivation

A cinema chain sells screen time and concessions. Each week it decides which releases get premium screens, how long to hold a film over, and how much food and staff to plan. These decisions rely mainly on budget and studio tracking data. We measure how much text, poster and audience-network analytics add to the studio facts a cinema already has, and we keep information available at booking separate from information that appears only after release.

## Key results

Models are trained on 2,472 films released in 2010–2018 and tested on 895 films released from 2019 to mid-2024.

| Feature block | Information | Model (CV-selected) | Test ROC-AUC | Test AUC, LightGBM for every block | Top-20% hit rate |
|---|---|---|---|---|---|
| A Studio facts | pre-release | random forest | 0.69 | 0.69 | 63% |
| B + Star network | pre-release | LightGBM | 0.71 | 0.71 | 61% |
| C + Poster vision | pre-release | random forest | 0.71 | 0.72 | 60% |
| D + Letterboxd social signals | retrospective (2026 snapshot) | LightGBM | 0.84 | 0.84 | 70% |
| D′ D without the three audience-size counts | retrospective (2026 snapshot) | LightGBM | 0.79 | 0.79 | 64% |

For each block we tune elastic-net logistic regression, random forest and LightGBM by randomised search with 5-fold CV on the training years and report the model with the best CV AUC. The LightGBM column holds the model type fixed. The top-20% hit rate is the share of the 20% highest-ranked test films that reached 2.5 times their budget. The base rate is 32%, and ranking by budget gives 39%.

- The star network adds 0.02 AUC (95% bootstrap CI 0.00–0.04). Poster features add nothing measurable.
- Letterboxd signals add 0.13 AUC over block C (95% CI 0.10–0.16) and 0.08 without the audience-size counts. The next step is to test whether first-week Letterboxd activity predicts attendance in weeks two to four.
- Pre-release Reddit share of voice and sentiment raise CV AUC from 0.668 to 0.673 (SD 0.04) on 650 films.
- With log worldwide gross as the outcome, ranking by budget finds 71% of the top-20% earners and the pre-release models find 72–73%. The models are most useful for identifying films that over- or under-perform relative to budget.
- Hit and flop reviews have similar overall tone (36% and 38% negative). The aspect analysis below shows clearer differences.
- Tree-based models outperform a feed-forward neural network, and the review text outperforms sentiment scores ([further checks](#further-checks)).

## Audience communities

Two films are linked when the same Letterboxd users log both (40,000 sampled users, cosine similarity, 15 nearest neighbours per film). Louvain community detection (modularity 0.65) gives 11 taste communities with very different hit rates.

![Letterboxd co-audience network of 3,355 films coloured by taste community](figures/fig_network.png)

| Taste community | Films | Hit rate | Median budget | Most-logged examples |
|---|---|---|---|---|
| Cultural-moment crossovers | 283 | 66% | $22M | Interstellar, Barbie, Parasite |
| Indian cinema | 220 | 55% | $7M | Dangal, PK, The Lunchbox |
| Superhero & franchise | 457 | 54% | $58M | Avengers: Infinity War, Avengers: Endgame, Inside Out |
| Modern horror | 297 | 52% | $7M | Nope, Pearl, The Conjuring |
| Korean & East Asian cinema | 225 | 45% | $7M | A Taxi Driver, Silenced, The Gangster, the Cop, the Devil |
| Mainstream comedy | 190 | 44% | $27M | 21 Jump Street, Ted, Grown Ups |
| Recent prestige & event films | 363 | 29% | $35M | Oppenheimer, The Batman, Spider-Man: No Way Home |
| Arthouse (A24-style) | 225 | 26% | $13M | 1917, Bohemian Rhapsody, Uncut Gems |
| Prestige & awards drama | 484 | 21% | $10M | The Theory of Everything, American Sniper, American Hustle |
| Sci-fi & action blockbusters | 437 | 21% | $28M | Pacific Rim, Godzilla, Men in Black 3 |
| French & European cinema | 174 | 14% | $9M | The Count of Monte Cristo, There's Still Tomorrow, A Little Something Extra |

Community names come from each community's most-logged titles. Films with concentrated audiences hit more often (48% in the lowest participation quintile, 33% in the highest).

## What audiences praise or criticise

We split English Letterboxd reviews into 42,117 sentences from 2,858 films. A classifier assigns each sentence to plot, acting, characters, pacing, visuals, music or other, and RoBERTa scores its sentiment.

![Share of review sentences by aspect and net sentiment by aspect, hits vs flops](figures/fig_aspect_hits.png)

- Plot accounts for 12.5% of sentences in hit reviews and 15.1% in flop reviews. Net sentiment on plot (% positive minus % negative) is −15 for hits and −26 for flops.
- Net sentiment on visuals is +17 for hits and +9 for flops. The plot and visuals sentiment gaps remain significant after a Holm correction across six aspects. Flop reviews also discuss pacing more often (4.3% of sentences against 3.2%).
- The twelve aspect features change test AUC by +0.004 for block C and −0.002 for block D. Both 95% intervals include zero.

The labelled set has 987 sentences, 587 sampled at random and 400 selected by keyword so that small aspects such as music are represented. We use weak supervision. An LLM labelled 787 training sentences with the codebook, and the classifier is evaluated on 200 hand-labelled sentences. Hyperparameters are tuned with 5-fold CV on the training labels.

| Classifier | CV macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|
| MiniLM sentence embeddings + logistic regression (selected) | 0.57 | **0.46** | 0.50 |
| TF-IDF + logistic regression | 0.49 | 0.36 | 0.42 |
| TF-IDF + kNN (cosine) | 0.36 | 0.28 | 0.42 |
| TF-IDF + Naive Bayes | 0.33 | 0.27 | 0.39 |
| Zero-shot NLI (DistilBERT-MNLI), no training | — | 0.23 | 0.25 |

With a macro-F1 of 0.46, we use the classifier for aspect shares across many sentences and not for single sentences. Characters (F1 0.21) and plot (0.40) are the weakest classes, and music (0.67) and other (0.62) the strongest.

## Further checks

These checks use the same temporal split, 25-draw randomised search, 5-fold CV and paired bootstrap as the main models.

| Model | Features | Test ROC-AUC (95% CI) |
|---|---|---|
| Logistic regression | Review sentiment scores only (RoBERTa, VADER) | 0.544 (0.502–0.584) |
| Random forest | Sentiment + aspect sentiment | 0.545 (0.506–0.591) |
| Logistic regression | Review text, TF-IDF | **0.642** (0.600–0.679) |
| Logistic regression | Review text, MiniLM sentence embeddings | 0.631 (0.591–0.668) |
| Feed-forward neural network | Review text, MiniLM sentence embeddings | 0.614 |
| Logistic regression | Studio facts + review embeddings | 0.710 |
| Feed-forward neural network | Blocks A / B / C / D / D′ | 0.698 / 0.706 / 0.710 / 0.803 / 0.733 |

- Sentiment scores alone perform close to chance, well below studio facts (0.692).
- Models trained on the review text improve on sentiment by 0.096 (TF-IDF, 95% CI 0.050–0.144) and 0.087 (MiniLM, CI 0.037–0.134). The content of reviews is more informative than their tone.
- Added to studio facts, review embeddings improve AUC by 0.018 (CI −0.015 to 0.050). Much of the text information overlaps with genre and other studio features.
- The feed-forward neural network is a multilayer perceptron tuned over layer sizes, L2 penalty, learning rate and batch size. It performs similarly to the other models on blocks A–C and worse than LightGBM on D (0.803 against 0.839) and D′ (0.733 against 0.795). It never has the best CV score, which is consistent with a small tabular training set of 2,472 films.
- The text models use the 2026 reviews and are retrospective, as is block D.

## Data

| Source | Content | Size |
|---|---|---|
| Letterboxd | film engagement, ratings, most-liked reviews, user–film diary ratings | 24k English reviews; 36M ratings on panel films |
| Reddit-Movie corpus (2018–2022) | time-stamped posts and comments in r/movies and four film subreddits | 971k posts |
| YouTube trailer comments | comments labelled negative / neutral / positive | 6,962 comments |
| TMDB (+ posters) | budget, worldwide revenue, genres, cast, release dates | 3,367 releases, 2010 – mid-2024; 3,334 posters |

The outcome `hit` equals 1 when worldwide revenue is at least 2.5 times production budget (38% of films). Sources, licences, snapshots and the files that contain original text are listed in [`data/README.md`](data/README.md). Variables and cleaning steps are in [`docs/data_description.docx`](docs/data_description.docx).

## Methods

- Text: sentiment-model benchmark on labelled comments (Twitter-RoBERTa macro-F1 0.79, DistilBERT-SST2 0.59, VADER 0.51), RoBERTa scores for Letterboxd reviews, an aspect classifier for review sentences, LDA topics selected by NPMI coherence, and weighted log-odds vocabulary.
- Image: CLIP ViT-B/32 zero-shot poster attributes from eight prompt pairs, colour and complexity features, and k-means poster styles.
- Network: a Letterboxd co-audience network with Louvain communities, centrality and participation, and a co-star network rebuilt each year from earlier films only (PageRank).
- Models: three tuned classifiers per feature block, a temporal train/test split, CV-based model selection, paired-bootstrap confidence intervals, permutation importance, a log-gross robustness check, a Reddit pre-release test with repeated CV, and the further checks above.

## Reproduce the results

All model results run from the files in this repository (Python 3.13).

```bash
pip install -r requirements.txt
```

```bash
python code/reproduce_models.py --quick
```

Quick mode takes about a minute and checks data loading, the split and the outputs with a small search. The full run takes 15–20 minutes, uses the same search as the reported results, and writes `outputs/model_results.csv`, `outputs/fixed_lightgbm_ablation.csv` and `outputs/summary.txt`.

```bash
python code/reproduce_models.py
```

The further checks also need `torch` and `transformers`. The first script embeds 23,840 reviews with MiniLM (about 5 minutes on a laptop CPU) and takes about 30 minutes in total.

```bash
python code/scripts/10_baselines_nn_text.py data outputs/further_checks
```

```bash
python code/scripts/10b_bootstrap.py data outputs/further_checks
```

Notebook Sections 7–8 (run from the "## 7. Predictive model" cell in `code/`) add the gross-target check, the Reddit pre-release test, the aspect-feature test and the figures. The aspect classifier (`code/scripts/09_aspect_classifier.py`, notebook Section 4.7) and notebook Sections 1–6 need the raw data dumps, which are not included, so their executed outputs are kept in the notebook and in `data/`.

## Repository layout

```
code/buzz_to_box_office.ipynb   main notebook (executed, with outputs)
code/reproduce_models.py        standalone reproduction of the model results
code/scripts/                   data collection and preprocessing (01–09), further checks (10, 10b)
data/                           modelling dataset, processed text and network data, model outputs
figures/                        all figures
docs/                           proposal, data description, report and slides (+ PDF previews)
```

## Limitations

- The Letterboxd snapshot postdates the theatrical runs, and log volume partly reflects box office. The 0.84 AUC is therefore retrospective, and the pre-release benchmark is 0.71.
- TMDB revenue is worldwide and community-edited, Letterboxd users skew young and cinephile, and Reddit movie mentions were linked automatically.
- Topics, communities and poster clusters were fitted on all films without the outcome.

## Notes

The datasets come from the public sources in [`data/README.md`](data/README.md) and remain under their original terms. Usernames and account IDs were removed. Code and text were developed with AI assistance (Claude), and CLIP was used as a zero-shot image model.
