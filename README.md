# From Social Buzz to Box Office

Social media analytics for cinema programming. A cinema chain is a retailer whose shelf space is screens and showtimes and whose margin comes mostly from concessions. This project asks which social signals — text, poster imagery and audience networks — tell an exhibitor which films will over- or under-deliver, beyond the studio facts it already has.

## Data

| Source | Content | Size |
|---|---|---|
| Letterboxd (Hugging Face research datasets) | film engagement counts, ratings, most-liked reviews, user–film diary ratings | 24k English reviews; 36M ratings on the panel films |
| Reddit-Movie corpus (Pushshift-based, 2018–2022) | time-stamped posts and comments in r/movies and four film subreddits | 971k posts |
| YouTube trailer comments (Hugging Face) | comments hand-labelled negative / neutral / positive | 6,962 comments |
| TMDB (+ poster images) | budget, worldwide revenue, genres, cast, release dates | 3,367 theatrical releases, 2010–mid-2024; 3,334 posters |

Outcome: `hit` = worldwide revenue ≥ 2.5 × production budget (38% of films); log gross is used as a robustness check. Train on 2010–2018 releases, test on 2019–mid-2024 releases (cinema-closure months excluded). See `docs/data_description.docx` for variables and cleaning.

## Methods

- **Text:** sentiment-model benchmark on labelled comments (VADER, DistilBERT-SST2, Twitter-RoBERTa), RoBERTa scoring of Letterboxd reviews, LDA topics tuned by NPMI coherence, weighted log-odds vocabulary.
- **Image:** CLIP ViT-B/32 zero-shot poster attributes, colour and complexity features, k-means poster styles.
- **Network:** Letterboxd co-audience film network with Louvain taste communities and centrality; time-respecting co-star network (PageRank) for star power.
- **Models:** elastic-net logistic regression, random forest and LightGBM with randomised search and 5-fold CV; cumulative feature-block ablation, paired-bootstrap confidence intervals, permutation importance.

## Key results (2019–2024 test films)

| Feature block | Information | Test ROC-AUC | Top-20% hit rate |
|---|---|---|---|
| A Studio facts | pre-release | 0.69 | 63% |
| B + Star network | pre-release | 0.71 | 62% |
| C + Poster vision | pre-release | 0.71 | 60% |
| D + Social signals | retrospective (2026 Letterboxd snapshot) | 0.84 | 70% |

Baselines: ranking by largest budget 39%, random 32%.

- Before release, little beyond studio facts helps: the star network adds +0.02 AUC (95% CI 0.00–0.04); poster features add nothing measurable.
- The retrospective Letterboxd model adds +0.13 AUC (95% CI 0.10–0.16). Because the snapshot postdates the theatrical run, this is not a booking-day forecast; whether first-week Letterboxd signals help predict weeks 2–4 attendance is a proposed next test.
- Pre-release Reddit buzz showed only a small gain (CV AUC 0.668 → 0.673) in this corpus and validation design.
- For total gross, budget alone already finds 71% of the top-20% grossers; the models' value is mainly in flagging films that over- or under-perform relative to budget.

## Repository layout

```
code/buzz_to_box_office.ipynb   main notebook (executed, with outputs)
code/scripts/                   raw-data collection and preprocessing (01–08b, run in order)
data/                           film-level modelling dataset, processed text/network data, model outputs
figures/                        all figures
docs/                           proposal, data description, written report, slides
```

## Reproducing

The raw dumps (several GB) are not included, so notebook Sections 1–6 keep their executed outputs as a record of how features were built (`code/scripts/` documents each step; they write to `data/processed/`).

Sections 7–8 — all models, tuning, ablation, bootstrap intervals, gross-target check and the Reddit pre-release test — run from the files in this repository. Open the notebook from `code/` and run from the "## 7. Predictive model" cell down (about 20 minutes on a laptop):

```bash
pip install pandas numpy scipy scikit-learn lightgbm matplotlib seaborn
```

The full pipeline also uses networkx, torch, transformers, vaderSentiment and pyarrow (Python 3.13).

## Limitations

- The Letterboxd snapshot is post-release and log volume is partly an outcome of the box office, so the 0.84 AUC is retrospective; the pre-release benchmark is 0.71.
- TMDB revenue is worldwide and community-edited; Letterboxd users skew young and cinephile; Reddit movie mentions were linked automatically.

## Notes

Datasets come from the public sources listed above and remain under their original terms; usernames and account ids were removed. Code and text were developed with AI assistance (Claude); CLIP was used as a zero-shot image model.
