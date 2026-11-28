"""Build the film-level panel: target films, outcome, and pre-release features
(production basics + star-power network computed only from films released earlier)."""
import pandas as pd, numpy as np, networkx as nx, itertools

R = "data/raw/tmdb/data"
m = pd.read_parquet(f"{R}/movies")
m["release_date"] = pd.to_datetime(m.release_date, errors="coerce")
g = pd.read_parquet(f"{R}/genres"); mg = pd.read_parquet(f"{R}/movie_genres")
cr = pd.read_parquet(f"{R}/credits"); ppl = pd.read_parquet(f"{R}/people")

# ---------- target set ----------
t = m[(m.release_date >= "2010-01-01") & (m.release_date <= "2024-06-30") & (m.budget >= 1e6) &
      (m.revenue >= 1e5) & (m.status == "Released") & m.imdb_id.notna()].copy()
closure = (t.release_date >= "2020-03-13") & (t.release_date <= "2021-06-30")
print("excluded for theatre closures:", closure.sum())
t = t[~closure].copy()
t["roi"] = t.revenue / t.budget
t["hit"] = (t.roi >= 2.5).astype(int)              # rule-of-thumb theatrical break-even incl. marketing
t["log_revenue"] = np.log10(t.revenue)
t["log_budget"] = np.log10(t.budget)
t["year"] = t.release_date.dt.year
t["month"] = t.release_date.dt.month
t["peak_season"] = t.month.isin([5, 6, 7, 11, 12]).astype(int)
t["is_english"] = (t.original_language == "en").astype(int)
t["runtime"] = t.runtime.fillna(t.runtime.median())

# franchise: belongs to a collection that already had an earlier release
coll = m[m.collection_id.notna()][["id", "collection_id", "release_date"]]
first = coll.groupby("collection_id").release_date.min()
t["franchise"] = t.collection_id.notna().astype(int)
t["sequel"] = [int(c == c and d > first.get(c, d)) for c, d in zip(t.collection_id, t.release_date)]

# genres one-hot
gen = mg.merge(g, left_on="genre_id", right_on="id", suffixes=("", "_g"))
gname = "name" if "name" in gen.columns else gen.columns[-1]
gd = pd.crosstab(gen.movie_id, gen[gname]).clip(0, 1)
gd.columns = ["g_" + c.lower().replace(" ", "_") for c in gd.columns]
t = t.merge(gd, left_on="id", right_index=True, how="left").fillna({c: 0 for c in gd.columns})

# ---------- star power: co-star network built only from earlier films ----------
cast = cr[(cr.type == "cast") & (cr["order"] < 5)][["movie_id", "person_id"]]
cast = cast.merge(m[["id", "release_date", "revenue"]], left_on="movie_id", right_on="id").drop(columns="id")
cast = cast[cast.release_date.notna()]
direc = cr[(cr.type == "crew") & (cr.job == "Director")][["movie_id", "person_id"]]
direc = direc.merge(m[["id", "release_date", "revenue"]], left_on="movie_id", right_on="id").drop(columns="id")

feat = []
years = sorted(t.year.unique())
for yr in years:
    cut = pd.Timestamp(f"{yr}-01-01")
    hist = cast[cast.release_date < cut]
    G = nx.Graph()
    for _, grp in hist.groupby("movie_id").person_id:
        G.add_edges_from(itertools.combinations(sorted(set(grp)), 2))
    pr = nx.pagerank(G, alpha=0.85) if G.number_of_nodes() else {}
    deg = dict(G.degree())
    prior_n = hist.groupby("person_id").size()
    prior_rev = hist[hist.revenue > 0].groupby("person_id").revenue.apply(lambda s: np.log10(s).mean())
    dh = direc[direc.release_date < cut]
    d_n = dh.groupby("person_id").size()
    d_rev = dh[dh.revenue > 0].groupby("person_id").revenue.apply(lambda s: np.log10(s).mean())
    for fid in t.loc[t.year == yr, "id"]:
        ppl_f = cast.loc[cast.movie_id == fid, "person_id"].tolist()
        dirs = direc.loc[direc.movie_id == fid, "person_id"].tolist()
        prs = [pr.get(p, 0) for p in ppl_f] or [0]
        feat.append(dict(
            id=fid,
            star_pagerank_max=max(prs) * 1e4, star_pagerank_sum=sum(prs) * 1e4,
            star_degree_max=max([deg.get(p, 0) for p in ppl_f] or [0]),
            star_prior_films=np.mean([prior_n.get(p, 0) for p in ppl_f] or [0]),
            star_prior_logrev=np.nanmax([prior_rev.get(p, np.nan) for p in ppl_f] or [np.nan]),
            dir_prior_films=max([d_n.get(p, 0) for p in dirs] or [0]),
            dir_prior_logrev=np.nanmax([d_rev.get(p, np.nan) for p in dirs] or [np.nan]),
            n_top_cast=len(ppl_f)))
    print(yr, G.number_of_nodes(), G.number_of_edges(), flush=True)

sf = pd.DataFrame(feat)
t = t.merge(sf, on="id", how="left")
for c in ["star_prior_logrev", "dir_prior_logrev"]:
    t[c + "_missing"] = t[c].isna().astype(int)
    t[c] = t[c].fillna(0)

keep = ["id", "imdb_id", "title", "release_date", "year", "month", "budget", "revenue", "roi", "hit",
        "log_revenue", "log_budget", "runtime", "peak_season", "is_english", "franchise", "sequel",
        "original_language", "overview", "tagline"] + list(gd.columns) + [c for c in sf.columns if c != "id"] + \
       ["star_prior_logrev_missing", "dir_prior_logrev_missing"]
t[keep].to_parquet("data/processed/panel_base.parquet", index=False)
print(t.shape, t.hit.mean())
