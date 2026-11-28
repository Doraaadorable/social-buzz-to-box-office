"""Topic model on English Letterboxd reviews.
The first pass (08_review_text.py) showed that non-English reviews and spoiler boilerplate form their own
topics and that held-out perplexity is not a reliable guide to k on short texts. This pass:
  1. keeps English reviews only (share of common English function words),
  2. strips spoiler warnings,
  3. tunes k for LDA by mean NPMI topic coherence (computed on document co-occurrence),
  4. writes per-review topic shares and an `is_english` flag back to the scored reviews."""
import re, numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import LatentDirichletAllocation

rv = pd.read_parquet("data/processed/lb_reviews_scored.parquet")
FUNC = set("the a an and of to is it this that in i was for with but as on are be have not you my so its it's at".split())
def eng_share(t):
    w = re.findall(r"[a-z']+", t.lower())
    return sum(x in FUNC for x in w) / max(len(w), 1)
rv["eng_share"] = rv.text.map(eng_share)
rv["is_english"] = ((rv.eng_share >= 0.12) | (rv.text.str.len() < 40) & (rv.eng_share > 0)).astype(int)
rv.to_parquet("data/processed/lb_reviews_scored.parquet", index=False)
en = rv[rv.is_english == 1].copy()
print("english reviews:", len(en), "of", len(rv))

clean = (en.text.str.lower()
         .str.replace(r"this review may contain spoilers\.?( i can handle the truth\.?)?", " ", regex=True)
         .str.replace(r"https?://\S+", " ", regex=True).str.replace(r"[^a-z' ]", " ", regex=True))
extra = """film movie films movies just like really watch watched watching rewatch one get got even also would could much know
think make made way thing things time see seen going lol im dont thats it's don't i'm didn't doesn't isn't can't i've
you're he's she's there's what's let's gonna wanna yeah oh ok okay literally actually definitely honestly kinda pretty
lot bit maybe still ever every two first last new old guy guys say said says let us truth handle review spoilers contain don doesn didn""".split()
stops = list(ENGLISH_STOP_WORDS.union(extra))
cv = CountVectorizer(stop_words=stops, min_df=20, max_df=0.15, token_pattern=r"(?u)\b[a-z][a-z']{2,}\b")
D = cv.fit_transform(clean); vocab = np.array(cv.get_feature_names_out())
Db = (D > 0).astype(np.float32).tocsc(); Nd = D.shape[0]
df_w = np.asarray(Db.sum(0)).ravel()

def npmi(top_idx):
    s = []
    for a in range(len(top_idx)):
        for b in range(a + 1, len(top_idx)):
            i, j = top_idx[a], top_idx[b]
            co = Db[:, i].multiply(Db[:, j]).sum()
            if co == 0:
                s.append(-1.0); continue
            p_ij, p_i, p_j = co / Nd, df_w[i] / Nd, df_w[j] / Nd
            s.append(np.log(p_ij / (p_i * p_j)) / -np.log(p_ij))
    return np.mean(s)

res = []
models = {}
for k in [5, 6, 7, 8, 10, 12]:
    lda = LatentDirichletAllocation(n_components=k, learning_method="batch", max_iter=30, random_state=42,
                                    doc_topic_prior=0.1, topic_word_prior=0.01)
    lda.fit(D)
    coh = np.mean([npmi(np.argsort(-c)[:10]) for c in lda.components_])
    res.append((k, coh, lda.perplexity(D))); models[k] = lda
    print(f"k={k} NPMI={coh:.4f}", flush=True)
tune = pd.DataFrame(res, columns=["k", "npmi_coherence", "perplexity"])
tune.to_csv("data/processed/lda_tuning.csv", index=False)
best_k = int(tune.sort_values("npmi_coherence", ascending=False).k.iloc[0])
lda = models[best_k]
theta = lda.transform(D)
tops = [", ".join(vocab[np.argsort(-c)[:12]]) for c in lda.components_]
pd.DataFrame({"topic": range(best_k), "top_words": tops,
              "npmi": [npmi(np.argsort(-c)[:10]) for c in lda.components_]}).to_csv("data/processed/lda_topics.csv", index=False)
for i, w in enumerate(tops):
    print(i, w)
td = pd.DataFrame(theta, columns=[f"topic_{i}" for i in range(best_k)])
td["id"] = en.id.values; td["likes"] = en.likes.values
td.to_parquet("data/processed/lb_review_topics.parquet", index=False)
print("best k by coherence:", best_k)
