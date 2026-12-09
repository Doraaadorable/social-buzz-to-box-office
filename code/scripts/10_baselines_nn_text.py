"""Further checks: a sentiment-score baseline, a feed-forward neural network on every feature block,
and film-level text models trained on the review text itself.

Run from the repository root:
    python code/scripts/10_baselines_nn_text.py data outputs/further_checks
Uses the same temporal split (train 2010-2018, test 2019-mid 2024), 25-draw randomised search and
5-fold stratified CV as the main models. Writes new_model_results.csv, part1.csv, emb.npy and preds.npy.
Then run 10b_bootstrap.py for paired-bootstrap confidence intervals."""
import sys, os, json, warnings, time, numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore"); torch.set_num_threads(4)
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier
D, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(D + "/film_level_dataset.csv"); rv = pd.read_csv(D + "/lb_reviews_scored.csv")
gcols=[c for c in df.columns if c.startswith("g_")]; attr=[c for c in df.columns if c.startswith("clip_")]; tcols=[c for c in df.columns if c.startswith("topic_")]
A=["log_budget","runtime","peak_season","is_english","franchise","sequel"]+gcols
B=A+["star_pagerank_max","star_pagerank_sum","star_degree_max","star_prior_films","star_prior_logrev","dir_prior_films","dir_prior_logrev","star_prior_logrev_missing","dir_prior_logrev_missing"]
C=B+attr+["brightness","saturation","colourfulness","dark_share","warm_share","visual_complexity"]+[c for c in df.columns if c.startswith("pstyle_")]
Dd=C+["lb_logs_pct","lb_review_rate","lb_rating","lb_rating_sd","lb_share_45plus","lb_share_lt2","rv_polarity","rv_neg_share","rv_likes_log","rv_len_log"]+tcols+["net_eigenvector","net_participation","net_betweenness","net_strength"]+[c for c in df.columns if c.startswith("comm_")]
Dp=[c for c in Dd if c not in ("lb_logs_pct","rv_likes_log","net_strength")]
df["rv_missing"]=df.rv_polarity.isna().astype(float)
SENT=["rv_polarity","rv_neg_share","rv_pos_share","rv_vader","rv_missing"]
ASP=[f"asp_{a}_{k}" for a in ["plot","acting","characters","pacing","visuals","music"] for k in ["share","net"]]
SENT_ASP=SENT+ASP
train, test = df[df.year<=2018], df[df.year>=2019]; ytr, yte = train.hit.values, test.hit.values
cv=StratifiedKFold(5,shuffle=True,random_state=42)
def lr(): return (make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(penalty="elasticnet",solver="saga",max_iter=4000)),
                  {"logisticregression__C":loguniform(1e-3,10),"logisticregression__l1_ratio":uniform(0,1)})
def rf(): return (make_pipeline(SimpleImputer(strategy="median"),RandomForestClassifier(random_state=42,n_jobs=2)),
                  {"randomforestclassifier__n_estimators":randint(200,600),"randomforestclassifier__max_depth":randint(3,14),
                   "randomforestclassifier__min_samples_leaf":randint(2,30),"randomforestclassifier__max_features":uniform(0.1,0.6)})
def lgb(): return (LGBMClassifier(random_state=42,verbose=-1,n_jobs=2),
                   {"n_estimators":randint(150,700),"learning_rate":loguniform(0.01,0.15),"num_leaves":randint(7,48),"min_child_samples":randint(10,80),
                    "subsample":uniform(0.6,0.4),"subsample_freq":[1],"colsample_bytree":uniform(0.4,0.6),"reg_lambda":loguniform(1e-3,10)})
MLP_GRID={"mlpclassifier__hidden_layer_sizes":[(32,),(64,),(128,),(64,32),(128,64),(256,128)],"mlpclassifier__alpha":loguniform(1e-5,1e-1),
          "mlpclassifier__learning_rate_init":loguniform(1e-4,1e-2),"mlpclassifier__batch_size":[32,64,128]}
def mlp(): return (make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                   MLPClassifier(max_iter=500,early_stopping=True,validation_fraction=0.15,n_iter_no_change=20,random_state=42)),MLP_GRID)
rows, P = [], {}
def fit(name, block, model, Xtr, Xte, est, grid, n_iter=25):
    t=time.time(); rs=RandomizedSearchCV(est,grid,n_iter=n_iter,scoring="roc_auc",cv=cv,random_state=42,n_jobs=1).fit(Xtr,ytr)
    p=rs.predict_proba(Xte)[:,1]; P[(block,model)]=p
    rows.append(dict(block=block,model=model,cv_auc=rs.best_score_,test_auc=roc_auc_score(yte,p),
                     top20=yte[p>=np.quantile(p,0.8)].mean(),best_params=json.dumps({k.split("__")[-1]:str(v) for k,v in rs.best_params_.items()})))
    print(f"{block:34s} {model:22s} CV {rs.best_score_:.3f} test {rows[-1]['test_auc']:.3f} ({time.time()-t:.0f}s)",flush=True)
# resume support: if part 1 already ran, reuse its scores (its predictions are refit in 10b_bootstrap.py)
if os.path.exists(OUT+"/part1.csv"):
    rows=pd.read_csv(OUT+"/part1.csv").to_dict("records"); SKIP=True
else: SKIP=False
# 1) sentiment-score baselines with all model families incl. FFNN
for bname,cols in ([] if SKIP else [("S Review sentiment only",SENT),("S+ Sentiment + aspect sentiment",SENT_ASP)]):
    for mname,f in [("Logistic (elastic net)",lr),("Random forest",rf),("LightGBM",lgb),("Feed-forward NN (MLP)",mlp)]:
        est,grid=f(); fit("",bname,mname,train[cols],test[cols],est,grid)
# 2) FFNN on the existing blocks
for bname,cols in [] if SKIP else [("A Studio facts",A),("B + Star network",B),("C + Poster vision",C),("D + Social signals",Dd),("D' Social, no audience-size counts",Dp)]:
    est,grid=mlp(); fit("",bname,"Feed-forward NN (MLP)",train[cols],test[cols],est,grid)
if not SKIP: pd.DataFrame(rows).to_csv(OUT+"/part1.csv",index=False)
# 3) film-level text models on review text
en=rv[rv.is_english==1].copy(); en["w"]=1+np.log1p(en.likes)
docs=en.groupby("id").review_text.apply(lambda s:" ".join(s.astype(str))).reindex(df.id).fillna("").to_numpy(dtype=object)
dtr, dte = docs[(df.year<=2018).values], docs[(df.year>=2019).values]
est=make_pipeline(TfidfVectorizer(stop_words="english",sublinear_tf=True,max_features=30000),LogisticRegression(max_iter=4000))
grid={"tfidfvectorizer__ngram_range":[(1,1),(1,2)],"tfidfvectorizer__min_df":[2,5,10],"logisticregression__C":loguniform(1e-2,10)}
fit("","T Review text (TF-IDF)","Logistic regression",dtr,dte,est,grid)
from transformers import AutoTokenizer, AutoModel
tok=AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2"); m=AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").eval()
def embed(texts,bs=64):
    out=[]
    for i in range(0,len(texts),bs):
        x=tok(list(texts[i:i+bs]),padding=True,truncation=True,max_length=256,return_tensors="pt")
        with torch.no_grad(): h=m(**x).last_hidden_state
        a=x["attention_mask"].unsqueeze(-1).float(); v=(h*a).sum(1)/a.sum(1)
        out.append(torch.nn.functional.normalize(v,dim=1).numpy())
    return np.vstack(out)
if os.path.exists(OUT+"/emb.npy"): E=np.load(OUT+"/emb.npy")
else:
    t=time.time(); E=embed([str(x) for x in en.review_text]); np.save(OUT+"/emb.npy",E); print("embedded",E.shape,f"{time.time()-t:.0f}s",flush=True)
ids=en.id.values; w=en.w.values
fe=pd.DataFrame(E*w[:,None]).groupby(ids).sum().div(pd.Series(w).groupby(ids).sum(),axis=0).reindex(df.id.values)
ecols=[f"emb_{i}" for i in range(fe.shape[1])]; fe.columns=ecols; fe.index=df.index
df2=pd.concat([df,fe],axis=1); tr2,te2=df2[df2.year<=2018],df2[df2.year>=2019]
TE=ecols+["rv_missing"]
for mname,f in [("Logistic (elastic net)",lr),("Feed-forward NN (MLP)",mlp)]:
    est,grid=f(); fit("","T Review embeddings (MiniLM)",mname,tr2[TE],te2[TE],est,grid)
for mname,f in [("Logistic (elastic net)",lr),("Feed-forward NN (MLP)",mlp)]:
    est,grid=f(); fit("","A + review embeddings",mname,tr2[A+TE],te2[A+TE],est,grid)
for mname,f in [("Logistic (elastic net)",lr),("LightGBM",lgb),("Feed-forward NN (MLP)",mlp)]:
    est,grid=f(); fit("","A + review sentiment",mname,train[A+SENT],test[A+SENT],est,grid)
R=pd.DataFrame(rows); R.to_csv(OUT+"/new_model_results.csv",index=False)
np.save(OUT+"/preds.npy",{f"{k[0]}|{k[1]}":v for k,v in P.items()},allow_pickle=True)
print("DONE")
