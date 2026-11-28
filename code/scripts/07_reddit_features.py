"""Time-stamped Reddit buzz around each release (r/movies + 4 recommendation subreddits, mid-2018 to 2022).
Pre-release window: 60 days before release. Early window: first 28 days after release.
Counts are normalised by total subreddit activity in the same month (share of voice)."""
import pandas as pd, numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

p = pd.read_parquet("data/processed/panel_base.parquet")[["id", "imdb_id", "title", "release_date", "hit"]]
p = p[(p.release_date >= "2018-09-01") & (p.release_date <= "2022-10-31")]
mm = pd.read_parquet("data/processed/reddit_mentions.parquet")
tu = pd.read_parquet("data/processed/reddit_turns.parquet")
month_vol = tu.groupby(tu.date.dt.to_period("M")).size()

mm = mm.merge(p[["imdb_id", "release_date"]], on="imdb_id")
mm["d"] = (mm.date - mm.release_date).dt.days
va = SentimentIntensityAnalyzer()
mm["vader"] = [va.polarity_scores(c)["compound"] if isinstance(c, str) and c else np.nan for c in mm.context]

def agg(w, tag):
    g = w.groupby("imdb_id")
    return pd.DataFrame({f"rd_{tag}_mentions": g.size(), f"rd_{tag}_users": g.user_id.nunique(),
                         f"rd_{tag}_upvotes": g.upvotes.sum(), f"rd_{tag}_sent": g.vader.mean(),
                         f"rd_{tag}_pos_share": g.vader.apply(lambda s: (s > 0.05).mean())})

pre = agg(mm[(mm.d >= -60) & (mm.d < 0)], "pre")
early = agg(mm[(mm.d >= 0) & (mm.d < 28)], "early")
f = p.set_index("imdb_id").join(pre).join(early)
for tag in ["pre", "early"]:
    for c in ["mentions", "users", "upvotes"]:
        f[f"rd_{tag}_{c}"] = f[f"rd_{tag}_{c}"].fillna(0)
vol = f.release_date.dt.to_period("M").map(month_vol).astype(float)
for tag in ["pre", "early"]:
    f[f"rd_{tag}_sov"] = 1000 * f[f"rd_{tag}_mentions"] / vol   # mentions per 1,000 posts that month
f.reset_index().to_parquet("data/processed/reddit_features.parquet", index=False)
mm[mm.d.between(-60, 120)][["imdb_id", "d", "user_id", "upvotes", "vader", "context"]].to_parquet("data/processed/reddit_release_window.parquet", index=False)
print(f.shape, (f.rd_pre_mentions > 0).mean(), (f.rd_early_mentions > 0).mean())
print(f.groupby("hit")[["rd_pre_sov", "rd_early_sov", "rd_early_sent"]].mean())
