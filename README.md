# From Social Buzz to Box Office

**Can social signals improve cinema programming decisions?**

Across 3,367 theatrical releases, models using only pre-release information reached **0.71 ROC-AUC** in predicting which films earn at least 2.5× their budget. A retrospective Letterboxd snapshot raised that to **0.84**, while time-stamped pre-release Reddit buzz showed little additional value. Review sentiment alone predicts hits barely better than chance (0.54); what reviews talk about carries more signal than how positive they are (0.64 from the review text itself).

[Notebook](code/buzz_to_box_office.ipynb) · [Report (PDF)](docs/report.pdf) · [Slides (PDF)](docs/slides.pdf) · [Reproduce the results](#reproduce-the-results) · [Data and sources](data/README.md)

![Test ROC-AUC by feature block: pre-release blocks reach 0.69-0.71, the retrospective Letterboxd blocks reach 0.79-0.84](figures/fig_headline_auc.png)

## Why it matters

A cinema chain is a retailer: its shelf space is screens and showtimes, and most of its margin comes from concessions sold to the audience a film attracts. Every week it decides which releases get premium screens, how long to hold a film over, and how much food and staff to plan. Those calls are made mostly on budget and studio tracking. This project measures, layer by layer, what text, poster-image and audience-network analytics add on top of the studio facts an exhibitor already has, and separates what is knowable on booking day from what only becomes visible after release.

## Key results

Test set: 895 films released 2019 – mid-2024; models trained on 2,472 films released 2010–2018.

| Feature block | Information | Model (CV-selected) | Test ROC-AUC | Test AUC, LightGBM for every block | Top-20% hit rate |
|---|---|---|---|---|---|
| A Studio facts | pre-release | random forest | 0.69 | 0.69 | 63% |
| B + Star network | pre-release | LightGBM | 0.71 | 0.71 | 61% |
| C + Poster vision | pre-release | random forest | 0.71 | 0.72 | 60% |
| D + Letterboxd social signals | retrospective (2026 snapshot) | LightGBM | 0.84 | 0.84 | 70% |
| D′ D without the three audience-size counts | retrospective (2026 snapshot) | LightGBM | 0.79 | 0.79 | 64% |

*Model selection rule:* for each block, three model types (elastic-net logistic regression, random forest, LightGBM) are tuned by randomised search with 5-fold CV on the training years, and the one with the best **CV** AUC is reported. Test data never influence the choice. The "LightGBM for every block" column holds the model type fixed, so differences between rows come from the features alone. Top-20% hit rate = share of the 20% highest-ranked test films that reached 2.5× budget (base rate 32%; ranking by largest budget gives 39%).

- **Before release, little beyond studio facts helps.** The star network adds a small but reliable +0.02 AUC (95% bootstrap CI 0.00–0.04); poster features add nothing measurable.
- **Retrospective audience signals carry the predictive power.** The Letterboxd model adds +0.13 AUC over block C (95% CI 0.10–0.16), and +0.08 even without audience-size counts (D′). Because the snapshot postdates the theatrical run, this is not a booking-day forecast; whether first-week Letterboxd signals can help predict weeks 2–4 attendance is the proposed next test.
- **Pre-release Reddit buzz showed only a small gain** (CV AUC 0.668 → 0.673, SD 0.04) on 650 films in this corpus and validation design.
- **Budget predicts gross, not the multiple.** With log gross as the target, ranking by budget already finds 71% of the top-20% grossers (pre-release models 72–73%). The models' value is in flagging films that over- or under-perform relative to budget.
- **Review tone barely separates hits from flops** (36% vs 38% negative reviews), but *what* reviews criticise does: an aspect classifier shows hit reviews are far less negative about the plot (see below). These aspect features explain reactions without improving the hit model.
- **Tree models beat a neural network, and review text beats sentiment** (see [Further checks](#further-checks-sentiment-baseline-neural-network-and-text-models)).

## Audience communities

The co-audience network links two films when the same Letterboxd users log both (40,000 sampled users, cosine similarity, 15 nearest neighbours per film). Louvain community detection (modularity 0.65) finds 11 taste communities whose commercial multiples differ sharply:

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

Community names were assigned by inspecting each community's most-logged titles. Films with niche, tightly knit audiences hit more often than crossover films (48% in the lowest participation quintile vs 33% in the highest).

## What audiences praise or criticise

A star rating says how much people liked a film, not why. Every English Letterboxd review is split into sentences (42,117 sentences on 2,858 films); a classifier tags each sentence with the part of the film it is about (plot, acting, characters, pacing, visuals, music or other), and RoBERTa scores its sentiment.

![Share of review sentences by aspect and net sentiment by aspect, hits vs flops](figures/fig_aspect_hits.png)

- **Plot is where hits and flops part ways.** Plot takes 12.5% of hit-review sentences vs 15.1% for flops, and its net sentiment (% positive − % negative) is −15 vs −26 points.
- **Visuals are the other clear gap:** +17 vs +9 points. Plot and visuals are the two sentiment gaps that survive a Holm correction across the six aspects; flop reviews also spend more of their sentences on pacing (4.3% vs 3.2%).
- **The aspects describe, they don't predict.** Adding the twelve aspect features changes test AUC by +0.004 for block C and −0.002 for block D, with both 95% intervals including zero.

**Labels and classifier.** 987 sentences (600 random, about 400 keyword-enriched so that small aspects such as music have examples) were labelled with a seven-category codebook using weak supervision: an LLM labelled 787 training sentences with the codebook, and the classifier was evaluated on 200 hand-labelled sentences. Hyperparameters were tuned with 5-fold CV on the training labels.

| Classifier | CV macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|
| MiniLM sentence embeddings + logistic regression (selected) | 0.57 | **0.46** | 0.50 |
| TF-IDF + logistic regression | 0.49 | 0.36 | 0.42 |
| TF-IDF + kNN (cosine) | 0.36 | 0.28 | 0.42 |
| TF-IDF + Naive Bayes | 0.33 | 0.27 | 0.39 |
| Zero-shot NLI (DistilBERT-MNLI), no training | — | 0.23 | 0.25 |

A macro-F1 of 0.46 makes aspect shares across many sentences informative, not single-sentence labels; characters (F1 0.21) and plot (0.40) are the weakest classes, music (0.67) and other (0.62) the strongest.

## Further checks: sentiment baseline, neural network and text models

Three further checks use the same temporal split, 25-draw randomised search, 5-fold CV and paired bootstrap as the main models.

| Model | Features | Test ROC-AUC (95% CI) |
|---|---|---|
| Logistic regression | Review sentiment scores only (RoBERTa, VADER) | 0.544 (0.502–0.584) |
| Random forest | Sentiment + aspect sentiment | 0.545 (0.506–0.591) |
| Logistic regression | Review text, TF-IDF | **0.642** (0.600–0.679) |
| Logistic regression | Review text, MiniLM sentence embeddings | 0.631 (0.591–0.668) |
| Feed-forward neural network | Review text, MiniLM sentence embeddings | 0.614 |
| Logistic regression | Studio facts + review embeddings | 0.710 |
| Feed-forward neural network | Blocks A / B / C / D / D′ | 0.698 / 0.706 / 0.710 / 0.803 / 0.733 |

- **Sentiment alone is close to a coin flip**, far below studio facts (0.692).
- **The review text itself beats sentiment** by 0.096 (TF-IDF, 95% CI 0.050–0.144) and 0.087 (MiniLM, CI 0.037–0.134): what reviewers write about matters more than how positive they are.
- **On top of studio facts, review text adds only 0.018** (CI −0.015 to 0.050), because it largely repeats information such as genre.
- **A feed-forward neural network** (multilayer perceptron tuned over layer sizes, L2 penalty, learning rate and batch size) matches the other models before release but trails LightGBM after release (0.803 vs 0.839 for D, 0.733 vs 0.795 for D′) and never has the best CV score: with 2,472 training films and tabular features, tree models fit better.
- Like block D, the text models use the 2026 reviews and are retrospective.

## Data

| Source | Content | Size |
|---|---|---|
| Letterboxd | film engagement, ratings, most-liked reviews, user–film diary ratings | 24k English reviews; 36M ratings on panel films |
| Reddit-Movie corpus (2018–2022) | time-stamped posts and comments in r/movies and four film subreddits | 971k posts |
| YouTube trailer comments | comments hand-labelled negative / neutral / positive | 6,962 comments |
| TMDB (+ posters) | budget, worldwide revenue, genres, cast, release dates | 3,367 releases, 2010 – mid-2024; 3,334 posters |

Outcome: `hit` = worldwide revenue ≥ 2.5 × production budget (38% of films). Links, licences, snapshots and which files contain original text: [`data/README.md`](data/README.md). Variables and cleaning: [`docs/data_description.docx`](docs/data_description.docx).

## Methods

- **Text:** sentiment-model benchmark on labelled comments (Twitter-RoBERTa macro-F1 0.79 vs DistilBERT-SST2 0.59 and VADER 0.51), RoBERTa scoring of Letterboxd reviews, an aspect classifier for review sentences (TF-IDF kNN / Naive Bayes / logistic regression vs MiniLM embeddings, selected by CV macro-F1), LDA topics tuned by NPMI coherence, weighted log-odds vocabulary.
- **Image:** CLIP ViT-B/32 zero-shot poster attributes from eight prompt pairs, colour and complexity features, k-means poster styles.
- **Network:** Letterboxd co-audience network with Louvain communities, centrality and participation (crossover); a co-star network rebuilt each year from earlier films only, for star power (PageRank).
- **Models:** three tuned classifiers per feature block, temporal train/test split, CV-based model selection, paired-bootstrap confidence intervals, permutation importance, and robustness checks (log-gross target, Reddit pre-release test with repeated CV); further checks with a sentiment-only baseline, a feed-forward neural network on every block, and film-level text models (TF-IDF and MiniLM embeddings).

## Reproduce the results

All model results run from the files in this repository (Python 3.13):

```bash
pip install -r requirements.txt
```

```bash
python code/reproduce_models.py --quick
```

Quick mode (about 1 minute) checks data loading, the train/test split and the outputs with a small search; its numbers are approximate. The full run (about 15–20 minutes on a laptop) uses the same 25-draw, 5-fold search as the reported results and writes `outputs/model_results.csv`, `outputs/fixed_lightgbm_ablation.csv` and `outputs/summary.txt`:

```bash
python code/reproduce_models.py
```

The further checks (sentiment baseline, neural network, text models) run from `data/` as well; the first script embeds 23,840 reviews with MiniLM (about 5 minutes on a laptop CPU, needs `torch` and `transformers`) and takes about 30 minutes in total:

```bash
python code/scripts/10_baselines_nn_text.py data outputs/further_checks
```

```bash
python code/scripts/10b_bootstrap.py data outputs/further_checks
```

The notebook's Sections 7–8 (open it from `code/` and run from the "## 7. Predictive model" cell) add the gross-target check, the Reddit pre-release test, the aspect-feature test and the figures. The aspect classifier itself (`code/scripts/09_aspect_classifier.py`, notebook Section 4.7) needs the raw review sentences and sentence embeddings, so its executed outputs are kept in the notebook and `data/`. Sections 1–6 need the raw dumps (several GB, not included) and keep their executed outputs as a record of how features were built; `code/scripts/` holds those preprocessing steps.

## Repository layout

```
code/buzz_to_box_office.ipynb   main notebook (executed, with outputs)
code/reproduce_models.py        standalone reproduction of the model results
code/scripts/                   raw-data collection and preprocessing (01–09), further checks (10, 10b)
data/                           modelling dataset, processed text and network data, model outputs
figures/                        all figures
docs/                           proposal, data description, report and slides (+ PDF previews)
```

## Limitations

- The Letterboxd snapshot is post-release and log volume is partly an outcome of the box office, so 0.84 is retrospective; the pre-release benchmark is 0.71.
- TMDB revenue is worldwide and community-edited; Letterboxd users skew young and cinephile; Reddit movie mentions were linked automatically.
- Topics, communities and poster clusters were fit on all films (unsupervised, without the outcome).

## Notes

Datasets come from the public sources in [`data/README.md`](data/README.md) and remain under their original terms; usernames and account ids were removed. Code and text were developed with AI assistance (Claude); CLIP was used as a zero-shot image model.
