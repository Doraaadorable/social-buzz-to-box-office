"""Benchmark three sentiment scorers on hand-labelled YouTube trailer comments
(0 = negative, 1 = neutral, 2 = positive) and cache the raw scores.
Thresholds are tuned on a 70% split and evaluated on the untouched 30%."""
import pandas as pd, numpy as np, torch, time, re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline

torch.set_num_threads(2)
y = pd.read_parquet("data/raw/yt_trailer_comments.parquet")
# the dump stores emoji as :shortcode: text; turn underscores into spaces so lexicons can read them
y["text"] = y.comment.str.replace(r":([a-z_\-]+):", lambda m: " " + m.group(1).replace("_", " ") + " ", regex=True)

va = SentimentIntensityAnalyzer()
y["vader"] = [va.polarity_scores(t)["compound"] for t in y.text]

def run(model, texts, bs=32):
    clf = pipeline("text-classification", model=model, top_k=None, truncation=True, max_length=128, device=-1)
    out = []
    for i in range(0, len(texts), bs):
        out += clf(texts[i:i + bs])
    return out

t0 = time.time()
sst = run("distilbert/distilbert-base-uncased-finetuned-sst-2-english", y.text.tolist())
y["sst2_pos"] = [{d["label"]: d["score"] for d in o}["POSITIVE"] for o in sst]
print("sst2", time.time() - t0, flush=True)
t0 = time.time()
rob = run("cardiffnlp/twitter-roberta-base-sentiment-latest", y.text.tolist())
for lab in ["negative", "neutral", "positive"]:
    y[f"rob_{lab}"] = [{d["label"]: d["score"] for d in o}[lab] for o in rob]
print("roberta", time.time() - t0, flush=True)
y.drop(columns=["__index_level_0__"]).to_parquet("data/processed/yt_sentiment_scores.parquet", index=False)
