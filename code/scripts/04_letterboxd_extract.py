"""Pull the Letterboxd social signals for every panel film:
film-level engagement counts (films.parquet) and the top popular reviews with like counts (review dump)."""
import json, re, pandas as pd, numpy as np
t = pd.read_parquet("data/processed/panel_base.parquet")[["id", "year"]]
lb = pd.read_parquet("data/raw/lb_films.parquet")
lb = lb[lb.tmdb_id.isin(t.id)].drop_duplicates("tmdb_id")
slug2id = dict(zip(lb.film_slug, lb.tmdb_id))
rows = []
with open("data/raw/lb_dump.jsonl") as f:
    for line in f:
        d = json.loads(line)
        slug = d["url"].rstrip("/").split("/")[-1]
        fid = slug2id.get(slug)
        if fid is None:
            continue
        for rank, r in enumerate(d.get("reviews") or []):
            likes = int(re.sub(r"[^0-9]", "", str(r.get("likes") or "0")) or 0)
            rows.append((fid, slug, rank + 1, r.get("username"), r.get("review_text") or "", likes))
rv = pd.DataFrame(rows, columns=["id", "film_slug", "rank", "username", "review_text", "likes"])
rv = rv[rv.review_text.str.strip().str.len() > 0]
rv.to_parquet("data/processed/lb_reviews.parquet", index=False)
cols = ["tmdb_id", "film_slug", "num_ratings", "mean_rating", "letterboxd_rating", "letterboxd_rating_count",
        "letterboxd_review_count", "themes", "mini_themes", "nanogenres"]
lb[cols].to_parquet("data/processed/lb_film_signals.parquet", index=False)
print(rv.shape, rv.id.nunique(), "films with reviews of", len(t), rv.groupby("id").size().describe())
