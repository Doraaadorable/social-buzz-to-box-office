"""Text analytics on Letterboxd popular reviews: transformer + lexicon sentiment, LDA topics
(number of topics tuned), and film-level aggregation (like-weighted)."""
import re, numpy as np, pandas as pd, torch, time
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.model_selection import train_test_split

torch.set_num_threads(2)
rv = pd.read_parquet("data/processed/lb_reviews.parquet")
rv["text"] = rv.review_text.str.replace(r"\s+", " ", regex=True).str.strip()

va = SentimentIntensityAnalyzer()
rv["vader"] = [va.polarity_scores(t)["compound"] for t in rv.text]

clf = pipeline("text-classification", model="cardiffnlp/twitter-roberta-base-sentiment-latest",
               top_k=None, truncation=True, max_length=128, device=-1)
t0, out = time.time(), []
texts = rv.text.tolist()
for i in range(0, len(texts), 32):
    out += clf(texts[i:i + 32])
    if i % 3200 == 0:
        print(i, round(time.time() - t0), flush=True)
for lab in ["negative", "neutral", "positive"]:
    rv[f"rob_{lab}"] = [{d["label"]: d["score"] for d in o}[lab] for o in out]
rv["rob_label"] = rv[["rob_negative", "rob_neutral", "rob_positive"]].values.argmax(1)  # 0 neg 1 neu 2 pos
rv["rob_polarity"] = rv.rob_positive - rv.rob_negative
rv.to_parquet("data/processed/lb_reviews_scored.parquet", index=False)

# ---------------- LDA topic model, k tuned on held-out perplexity ----------------
stop_extra = ["film", "movie", "films", "movies", "just", "like", "really", "watch", "watched", "watching",
              "one", "get", "got", "even", "also", "would", "could", "much", "know", "think", "make",
              "made", "way", "thing", "things", "time", "see", "seen", "going", "lol", "im", "dont", "thats", "it's", "don't", "i'm"]
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
stops = list(ENGLISH_STOP_WORDS.union(stop_extra))
docs = rv.text.str.lower().str.replace(r"[^a-z' ]", " ", regex=True)
cv = CountVectorizer(stop_words=stops, min_df=15, max_df=0.3, token_pattern=r"(?u)\b[a-z][a-z']{2,}\b")
D = cv.fit_transform(docs)
tr, te = train_test_split(np.arange(D.shape[0]), test_size=0.2, random_state=42)
res = []
for k in [6, 8, 10, 12, 15]:
    lda = LatentDirichletAllocation(n_components=k, learning_method="online", random_state=42, max_iter=15, batch_size=1024)
    lda.fit(D[tr])
    res.append((k, lda.perplexity(D[te])))
    print("k", k, "perplexity", round(res[-1][1], 1), flush=True)
pd.DataFrame(res, columns=["k", "heldout_perplexity"]).to_csv("data/processed/lda_tuning.csv", index=False)
# perplexity keeps falling with k on short texts, so pick the elbow: first k whose gain over the previous k is < 2%
ks = [r[0] for r in res]; pp = [r[1] for r in res]
best_k = ks[-1]
for i in range(1, len(ks)):
    if (pp[i - 1] - pp[i]) / pp[i - 1] < 0.02:
        best_k = ks[i - 1]; break
lda = LatentDirichletAllocation(n_components=best_k, learning_method="online", random_state=42, max_iter=25, batch_size=1024)
theta = lda.fit_transform(D)
vocab = np.array(cv.get_feature_names_out())
tops = [", ".join(vocab[np.argsort(-c)[:12]]) for c in lda.components_]
pd.DataFrame({"topic": range(best_k), "top_words": tops}).to_csv("data/processed/lda_topics.csv", index=False)
for i, w in enumerate(tops):
    print(i, w)
td = pd.DataFrame(theta, columns=[f"topic_{i}" for i in range(best_k)])
td["id"] = rv.id.values; td["likes"] = rv.likes.values
td.to_parquet("data/processed/lb_review_topics.parquet", index=False)
print("best k", best_k)
