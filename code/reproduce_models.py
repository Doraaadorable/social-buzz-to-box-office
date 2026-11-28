"""Reproduce the hit/flop model results from the files in this repository.

Run from the repository root:
    python code/reproduce_models.py --quick   # ~1 min: checks data loading, splits and outputs (numbers are rough)
    python code/reproduce_models.py           # ~15-20 min: full tuning, matches the reported results

Writes outputs/model_results.csv, outputs/fixed_lightgbm_ablation.csv and outputs/summary.txt.
"""
import argparse, os, warnings
import numpy as np, pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="3 search draws and 3 folds instead of 25 and 5")
ap.add_argument("--data", default="data/film_level_dataset.csv")
ap.add_argument("--out", default="outputs")
args = ap.parse_args()
N_ITER, N_FOLDS = (3, 3) if args.quick else (25, 5)
os.makedirs(args.out, exist_ok=True)

# ---------- data and feature blocks (same definitions as notebook Section 7) ----------
df = pd.read_csv(args.data)
gcols = [c for c in df.columns if c.startswith("g_")]
attr = [c for c in df.columns if c.startswith("clip_")]
tcols = [c for c in df.columns if c.startswith("topic_")]
A = ["log_budget", "runtime", "peak_season", "is_english", "franchise", "sequel"] + gcols
B = A + ["star_pagerank_max", "star_pagerank_sum", "star_degree_max", "star_prior_films", "star_prior_logrev",
         "dir_prior_films", "dir_prior_logrev", "star_prior_logrev_missing", "dir_prior_logrev_missing"]
C = B + attr + ["brightness", "saturation", "colourfulness", "dark_share", "warm_share", "visual_complexity"] + \
    [c for c in df.columns if c.startswith("pstyle_")]
D = C + ["lb_logs_pct", "lb_review_rate", "lb_rating", "lb_rating_sd", "lb_share_45plus", "lb_share_lt2",
         "rv_polarity", "rv_neg_share", "rv_likes_log", "rv_len_log"] + tcols + \
    ["net_eigenvector", "net_participation", "net_betweenness", "net_strength"] + [c for c in df.columns if c.startswith("comm_")]
D_noSize = [c for c in D if c not in ("lb_logs_pct", "rv_likes_log", "net_strength")]
BLOCKS = {"A Studio facts": A, "B + Star network": B, "C + Poster vision": C, "D + Social signals": D,
          "D' Social, no audience-size counts": D_noSize}
TIMING = {b: ("retrospective" if b.startswith("D") else "pre-release") for b in BLOCKS}

train, test = df[df.year <= 2018], df[df.year >= 2019]
assert len(df) == 3367 and len(train) == 2472 and len(test) == 895, "unexpected panel size or split"
print(f"panel {len(df)} films | train {len(train)} (2010-2018) | test {len(test)} (2019-mid 2024) | "
      f"search: {N_ITER} draws x {N_FOLDS}-fold CV{' (QUICK MODE)' if args.quick else ''}")

MODELS = {
    "Logistic (elastic net)": (make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               LogisticRegression(penalty="elasticnet", solver="saga", max_iter=4000)),
                               {"logisticregression__C": loguniform(1e-3, 10), "logisticregression__l1_ratio": uniform(0, 1)}),
    "Random forest": (make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(random_state=42, n_jobs=2)),
                      {"randomforestclassifier__n_estimators": randint(200, 600), "randomforestclassifier__max_depth": randint(3, 14),
                       "randomforestclassifier__min_samples_leaf": randint(2, 30), "randomforestclassifier__max_features": uniform(0.1, 0.6)}),
    "LightGBM": (LGBMClassifier(random_state=42, verbose=-1, n_jobs=2),
                 {"n_estimators": randint(150, 700), "learning_rate": loguniform(0.01, 0.15), "num_leaves": randint(7, 48),
                  "min_child_samples": randint(10, 80), "subsample": uniform(0.6, 0.4), "subsample_freq": [1],
                  "colsample_bytree": uniform(0.4, 0.6), "reg_lambda": loguniform(1e-3, 10)}),
}

# ---------- tune every model on every block (training years only) ----------
cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=42)
rows, preds = [], {}
for bname, cols in BLOCKS.items():
    for mname, (est, grid) in MODELS.items():
        rs = RandomizedSearchCV(est, grid, n_iter=N_ITER, scoring="roc_auc", cv=cv, random_state=42, n_jobs=1)
        rs.fit(train[cols], train.hit)
        p = rs.predict_proba(test[cols])[:, 1]
        preds[(bname, mname)] = p
        rows.append(dict(block=bname, information=TIMING[bname], model=mname, cv_auc=rs.best_score_,
                         test_auc=roc_auc_score(test.hit, p), top20_hit_rate=test.hit[p >= np.quantile(p, 0.8)].mean()))
        print(f"  {bname:36s} {mname:24s} CV {rs.best_score_:.3f}  test {rows[-1]['test_auc']:.3f}", flush=True)
res = pd.DataFrame(rows)
res.round(4).to_csv(f"{args.out}/model_results.csv", index=False)

# model selection rule: best CV AUC on the training years, never test AUC
best = res.loc[res.groupby("block").cv_auc.idxmax()].set_index("block").loc[list(BLOCKS)]
fixed = res[res.model == "LightGBM"].set_index("block").loc[list(BLOCKS), ["information", "cv_auc", "test_auc", "top20_hit_rate"]]
fixed.round(4).to_csv(f"{args.out}/fixed_lightgbm_ablation.csv")

# paired bootstrap of AUC gains for the fixed-model (LightGBM) comparison
rng, y = np.random.default_rng(42), test.hit.values
def gain(b1, b0, n=1000):
    p1, p0, g = preds[(b1, "LightGBM")], preds[(b0, "LightGBM")], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            g.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]))
    return np.mean(g), *np.percentile(g, [2.5, 97.5])
ci = pd.DataFrame([(f"{b1.split(' ')[0]} vs {b0.split(' ')[0]}", *gain(b1, b0)) for b1, b0 in
                   [("B + Star network", "A Studio facts"), ("C + Poster vision", "B + Star network"),
                    ("D + Social signals", "C + Poster vision"), ("D' Social, no audience-size counts", "C + Poster vision")]],
                  columns=["comparison", "auc_gain", "ci_low", "ci_high"])

def top20(score):
    s = pd.Series(score, index=test.index); return test.hit[s >= s.quantile(0.8)].mean()
base = pd.Series({"random pick": test.hit.mean(), "largest budgets": top20(test.log_budget.values)})

summary = "\n\n".join([
    "CV-selected model per block (selection by training-years CV AUC):\n" +
    best[["information", "model", "cv_auc", "test_auc", "top20_hit_rate"]].round(3).to_string(),
    "Same model for every block (LightGBM):\n" + fixed.round(3).to_string(),
    "Paired bootstrap of test-AUC gains, LightGBM held fixed (1,000 resamples):\n" + ci.round(3).to_string(index=False),
    "Top-20% hit-rate baselines:\n" + base.round(3).to_string()])
print("\n" + summary)
open(f"{args.out}/summary.txt", "w").write(summary + "\n")
