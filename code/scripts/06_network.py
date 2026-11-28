"""Network analytics on Letterboxd: build a film-film co-audience network from the
user-film bipartite graph, detect taste communities (Louvain), and compute each film's
centrality and audience breadth (participation coefficient)."""
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
import scipy.sparse as sp, networkx as nx
from networkx.algorithms.community import louvain_communities, modularity

sig = pd.read_parquet("data/processed/lb_film_signals.parquet")
panel = pd.read_parquet("data/processed/panel_base.parquet")[["id", "title", "year"]]
sig = sig[sig.tmdb_id.isin(panel.id)]
slugs = pa.array(sig.film_slug.tolist())
code = {s: i for i, s in enumerate(sig.film_slug)}

pf = pq.ParquetFile("data/raw/lb_ratings.parquet")
U, F, Rt = [], [], []
for b in pf.iter_batches(batch_size=2_000_000, columns=["user_id", "film_slug", "rating"]):
    mask = pc.is_in(b.column("film_slug"), value_set=slugs)
    b = b.filter(mask)
    if b.num_rows == 0:
        continue
    U.append(b.column("user_id").to_numpy())
    F.append(np.array([code[s] for s in b.column("film_slug").to_pylist()], dtype=np.int32))
    Rt.append(b.column("rating").to_numpy())
U, F, Rt = np.concatenate(U), np.concatenate(F), np.concatenate(Rt)
print("ratings on panel films:", len(U), flush=True)

# per-film audience stats from the full bipartite graph
films = sig.reset_index(drop=True)
films["lb_sample_raters"] = np.bincount(F, minlength=len(films))
films["lb_sample_mean"] = np.bincount(F, weights=Rt, minlength=len(films)) / np.maximum(films.lb_sample_raters, 1)
films["lb_share_45plus"] = np.bincount(F, weights=(Rt >= 4.5), minlength=len(films)) / np.maximum(films.lb_sample_raters, 1)
films["lb_share_lt2"] = np.bincount(F, weights=(Rt < 2), minlength=len(films)) / np.maximum(films.lb_sample_raters, 1)
# rating polarisation: std of ratings
sq = np.bincount(F, weights=Rt ** 2, minlength=len(films)) / np.maximum(films.lb_sample_raters, 1)
films["lb_rating_sd"] = np.sqrt(np.maximum(sq - films.lb_sample_mean ** 2, 0))

# co-audience projection using a random sample of active users
rng = np.random.default_rng(42)
users, cnt = np.unique(U, return_counts=True)
active = users[cnt >= 10]
samp = rng.choice(active, size=min(40000, len(active)), replace=False)
keep = np.isin(U, samp)
uidx = {u: i for i, u in enumerate(samp)}
rows = np.array([uidx[u] for u in U[keep]]); cols = F[keep]
X = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(samp), len(films)))
co = (X.T @ X).toarray()
n = np.diag(co).copy()
cos = co / np.sqrt(np.outer(n, n) + 1e-9)
np.fill_diagonal(cos, 0)

K = 15
G = nx.Graph()
G.add_nodes_from(range(len(films)))
for i in range(len(films)):
    if n[i] < 5:
        continue
    nb = np.argsort(-cos[i])[:K]
    for j in nb:
        if cos[i, j] > 0:
            G.add_edge(i, int(j), weight=float(cos[i, j]))
print("graph:", G.number_of_nodes(), G.number_of_edges(), flush=True)

# tune Louvain resolution by modularity
best = None
for res in [0.6, 0.8, 1.0, 1.2, 1.5]:
    comms = louvain_communities(G, weight="weight", resolution=res, seed=42)
    q = modularity(G, comms, weight="weight")
    print("resolution", res, "communities", len(comms), "modularity", round(q, 4))
    if best is None or q > best[0]:
        best = (q, res, comms)
q, res, comms = best
comm_of = {v: c for c, cs in enumerate(sorted(comms, key=len, reverse=True)) for v in cs}
films["community"] = [comm_of[i] for i in range(len(films))]

strength = dict(G.degree(weight="weight"))
eig = nx.eigenvector_centrality_numpy(G, weight="weight")
btw = nx.betweenness_centrality(G, k=400, weight=None, seed=42)
pc_ = {}
for v in G.nodes:
    s = strength[v]
    if s == 0:
        pc_[v] = 0; continue
    by = {}
    for u, d in G[v].items():
        by[comm_of[u]] = by.get(comm_of[u], 0) + d["weight"]
    pc_[v] = 1 - sum((x / s) ** 2 for x in by.values())
films["net_strength"] = [strength[i] for i in range(len(films))]
films["net_eigenvector"] = [eig[i] for i in range(len(films))]
films["net_betweenness"] = [btw[i] for i in range(len(films))]
films["net_participation"] = [pc_[i] for i in range(len(films))]
films.drop(columns=["themes", "mini_themes", "nanogenres"]).to_parquet("data/processed/network_features.parquet", index=False)
nx.write_gexf(G, "data/processed/coaudience_network.gexf")
pd.DataFrame({"resolution": [res], "modularity": [q], "n_communities": [len(comms)]}).to_csv("data/processed/network_summary.csv", index=False)
print("best resolution", res, "Q", round(q, 3))
