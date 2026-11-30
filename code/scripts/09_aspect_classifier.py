"""Aspect classification of Letterboxd review sentences.

Codebook: Plot, Acting, Characters, Pacing, Visuals, Music, Other.
Labelled set: 987 sentences (600 random + ~400 keyword-enriched so that small aspects have enough examples).
First-pass labels were generated with an LLM following the codebook. A stratified 200-sentence sample was labelled
by hand; these human labels replace the LLM labels for those sentences and serve as the held-out test set; the other 787
sentences are used for training and 5-fold CV tuning (macro-F1).

Classifiers: TF-IDF + kNN (cosine), Multinomial Naive Bayes, logistic regression; MiniLM sentence embeddings +
logistic regression; zero-shot NLI as a no-training reference. The CV-selected model is refit on all 987 labels and
applied to every English review sentence; RoBERTa scores the sentiment of each aspect sentence (cached scores reused),
and sentences are aggregated to film-level aspect features."""
import re, sys, json, numpy as np, pandas as pd, torch, time
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModel, pipeline

torch.set_num_threads(2)
OUT = "aspects/"
ASPECTS = ["Plot", "Acting", "Characters", "Pacing", "Visuals", "Music", "Other"]
lab = pd.read_csv(OUT + "labels_llm.csv")
hum = pd.read_csv("human/human_labels_merged.csv")[["sid", "human", "human2"]]
lab = lab.merge(hum, on="sid", how="left")
lab["llm_primary"] = lab.primary
lab["label_source"] = np.where(lab.human.notna(), "human", "llm")
lab["primary"] = lab.human.fillna(lab.primary)
lab["secondary"] = np.where(lab.human.notna(), lab.human2.fillna(""), lab.secondary.fillna(""))
lab.drop(columns=["human", "human2"]).to_csv(OUT + "labels_final.csv", index=False)
S = pd.read_parquet(OUT + "sentences.parquet")
S = S[~S.sentence.str.strip().str.lower().str.match(r"^i can handle the truth\.?$")].reset_index(drop=True)

# ---------- split ----------
tr, te = lab[lab.label_source == "llm"], lab[lab.label_source == "human"]   # test on the 200 human-labelled sentences
cv = StratifiedKFold(5, shuffle=True, random_state=42)
res, preds, searches = [], {}, {}
from sklearn.base import clone

def score(name, model, pred, params=""):
    res.append(dict(model=name, best_params=params, cv_macro_f1=getattr(model, "best_score_", np.nan),
                    test_macro_f1=f1_score(te.primary, pred, average="macro"), test_accuracy=accuracy_score(te.primary, pred)))
    preds[name] = pred
    print(f"{name:38s} CV {res[-1]['cv_macro_f1']:.3f}  test macro-F1 {res[-1]['test_macro_f1']:.3f}", flush=True)

tf = dict(tfidfvectorizer__ngram_range=[(1, 1), (1, 2)], tfidfvectorizer__min_df=[1, 2], tfidfvectorizer__sublinear_tf=[True])
grids = {
    "TF-IDF + kNN (cosine)": (make_pipeline(TfidfVectorizer(stop_words="english"), KNeighborsClassifier(metric="cosine")),
                              {**tf, "kneighborsclassifier__n_neighbors": [3, 5, 9, 15, 25], "kneighborsclassifier__weights": ["uniform", "distance"]}),
    "TF-IDF + Naive Bayes": (make_pipeline(TfidfVectorizer(stop_words="english"), MultinomialNB()),
                             {**tf, "multinomialnb__alpha": [0.01, 0.05, 0.1, 0.3, 1.0]}),
    "TF-IDF + Logistic regression": (make_pipeline(TfidfVectorizer(stop_words="english"), LogisticRegression(max_iter=3000, class_weight="balanced")),
                                     {**tf, "logisticregression__C": [0.3, 1, 3, 10, 30]}),
}
for name, (est, grid) in grids.items():
    gs = GridSearchCV(est, grid, scoring="f1_macro", cv=cv, n_jobs=2).fit(tr.sentence, tr.primary)
    searches[name] = gs
    score(name, gs, gs.predict(te.sentence), json.dumps({k.split("__")[1]: str(v) for k, v in gs.best_params_.items()}))

# ---------- sentence embeddings ----------
tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
emb_model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").eval()
def embed(texts, bs=128):
    out = []
    for i in range(0, len(texts), bs):
        x = tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=96, return_tensors="pt")
        with torch.no_grad():
            h = emb_model(**x).last_hidden_state
        m = x["attention_mask"].unsqueeze(-1).float()
        v = (h * m).sum(1) / m.sum(1)
        out.append(torch.nn.functional.normalize(v, dim=1).numpy())
    return np.vstack(out)
Etr, Ete = embed(tr.sentence.tolist()), embed(te.sentence.tolist())
gs = GridSearchCV(LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": [0.3, 1, 3, 10, 30]},
                  scoring="f1_macro", cv=cv).fit(Etr, tr.primary)
searches["MiniLM embeddings + Logistic regression"] = gs
score("MiniLM embeddings + Logistic regression", gs, gs.predict(Ete), json.dumps(gs.best_params_))

# ---------- zero-shot NLI baseline (no training labels) ----------
zs = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli", device=-1)
HYP = {"Plot": "the story or plot", "Acting": "the acting or performances", "Characters": "the characters",
       "Pacing": "the pacing or length", "Visuals": "the visuals or cinematography", "Music": "the music or sound",
       "Other": "something else"}
inv = {v: k for k, v in HYP.items()}
zp = [inv[o["labels"][0]] for o in zs(te.sentence.tolist(), candidate_labels=list(HYP.values()), hypothesis_template="This review sentence is about {}.")]
res.append(dict(model="Zero-shot NLI (DistilBERT-MNLI)", best_params="no training", cv_macro_f1=np.nan,
                test_macro_f1=f1_score(te.primary, zp, average="macro"), test_accuracy=accuracy_score(te.primary, zp)))
preds["Zero-shot NLI (DistilBERT-MNLI)"] = zp
print("zero-shot", round(res[-1]["test_macro_f1"], 3), flush=True)

R = pd.DataFrame(res)
R.to_csv(OUT + "aspect_classifier_results.csv", index=False)
# choose on CV (zero-shot has no CV score and is a reference only)
best = R.dropna(subset=["cv_macro_f1"]).sort_values("cv_macro_f1", ascending=False).iloc[0]
print("selected by CV:", best.model)
rep = classification_report(te.primary, preds[best.model], labels=ASPECTS, output_dict=True, zero_division=0)
pd.DataFrame(rep).T.to_csv(OUT + "aspect_classifier_report.csv")
cm = confusion_matrix(te.primary, preds[best.model], labels=ASPECTS)
pd.DataFrame(cm, index=ASPECTS, columns=ASPECTS).to_csv(OUT + "aspect_confusion.csv")
pd.DataFrame({"sid": te.sid, "true": te.primary, "pred": preds[best.model]}).to_csv(OUT + "aspect_test_predictions.csv", index=False)

# ---------- refit on all labels, apply to every sentence ----------
final = clone(searches[best.model].best_estimator_)
if best.model.startswith("MiniLM"):
    final.fit(embed(lab.sentence.tolist()), lab.primary); proba = final.predict_proba(embed(S.sentence.tolist()))
else:
    final.fit(lab.sentence, lab.primary); proba = final.predict_proba(S.sentence)
classes = final.classes_
S["aspect"] = classes[proba.argmax(1)]
S["aspect_conf"] = proba.max(1)
print(S.aspect.value_counts(normalize=True).round(3).to_dict(), flush=True)

# ---------- sentence sentiment for aspect sentences ----------
old = pd.read_parquet(OUT + "sentences_scored.parquet")[["id", "sentence", "s_pos", "s_neg", "s_label"]].dropna(subset=["s_pos"])
S = S.merge(old, on=["id", "sentence"], how="left")
asp_all = S[S.aspect != "Other"]
asp = asp_all[asp_all.s_pos.isna()].copy()
print("aspect sentences", len(asp_all), "already scored", asp_all.s_pos.notna().sum(), "to score", len(asp), flush=True)
clf = pipeline("text-classification", model="cardiffnlp/twitter-roberta-base-sentiment-latest", top_k=None,
               truncation=True, max_length=96, device=-1)
t0, out, texts = time.time(), [], asp.sentence.tolist()
for i in range(0, len(texts), 64):
    out += clf(texts[i:i + 64])
    if i % 6400 == 0:
        print("sentiment", i, len(texts), round(time.time() - t0), flush=True)
sc = pd.DataFrame([{d["label"]: d["score"] for d in o} for o in out], index=asp.index)
asp["s_pos"], asp["s_neg"] = sc.positive, sc.negative
asp["s_label"] = np.where(sc.values.argmax(1) == list(sc.columns).index("positive"), "pos",
                          np.where(sc.values.argmax(1) == list(sc.columns).index("negative"), "neg", "neu"))
for c in ["s_pos", "s_neg", "s_label"]:
    S.loc[asp.index, c] = asp[c]
S.loc[S.aspect == "Other", ["s_pos", "s_neg", "s_label"]] = np.nan
S.to_parquet(OUT + "sentences_scored.parquet", index=False)

# ---------- film-level aspect features ----------
n_all = S.groupby("id").size()
f = pd.DataFrame(index=n_all.index)
for a in ASPECTS[:-1]:
    g = S[S.aspect == a].groupby("id")
    f[f"asp_{a.lower()}_share"] = (g.size() / n_all).fillna(0)
    f[f"asp_{a.lower()}_net"] = (g.s_label.apply(lambda s: (s == "pos").mean() - (s == "neg").mean())).reindex(f.index)
f["asp_n_sentences"] = n_all
f.reset_index().rename(columns={"index": "id"}).to_csv(OUT + "film_aspect_features.csv", index=False)
print("film aspect features", f.shape)
