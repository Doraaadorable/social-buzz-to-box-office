"""Paired-bootstrap confidence intervals for the further checks.
Run after 10_baselines_nn_text.py:  python code/scripts/10b_bootstrap.py data outputs/further_checks"""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import loguniform, randint, uniform
D,OUT=sys.argv[1],sys.argv[2]
df=pd.read_csv(D+"/film_level_dataset.csv"); df["rv_missing"]=df.rv_polarity.isna().astype(float)
gcols=[c for c in df.columns if c.startswith("g_")]; A=["log_budget","runtime","peak_season","is_english","franchise","sequel"]+gcols
SENT=["rv_polarity","rv_neg_share","rv_pos_share","rv_vader","rv_missing"]
ASP=[f"asp_{a}_{k}" for a in ["plot","acting","characters","pacing","visuals","music"] for k in ["share","net"]]
tr,te=df[df.year<=2018],df[df.year>=2019]; y=te.hit.values; cv=StratifiedKFold(5,shuffle=True,random_state=42)
def fit(est,grid,cols):
    rs=RandomizedSearchCV(est,grid,n_iter=25,scoring="roc_auc",cv=cv,random_state=42,n_jobs=1).fit(tr[cols],tr.hit); return rs.predict_proba(te[cols])[:,1]
LR=(make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(penalty="elasticnet",solver="saga",max_iter=4000)),{"logisticregression__C":loguniform(1e-3,10),"logisticregression__l1_ratio":uniform(0,1)})
RF=(make_pipeline(SimpleImputer(strategy="median"),RandomForestClassifier(random_state=42,n_jobs=2)),{"randomforestclassifier__n_estimators":randint(200,600),"randomforestclassifier__max_depth":randint(3,14),"randomforestclassifier__min_samples_leaf":randint(2,30),"randomforestclassifier__max_features":uniform(0.1,0.6)})
P=np.load(OUT+"/preds.npy",allow_pickle=True).item()
P["A Studio facts|Random forest"]=fit(*RF,A); P["S|Logistic"]=fit(*LR,SENT); P["S+|Random forest"]=fit(*RF,SENT+ASP)
for k in P: print(f"{k:55s} {roc_auc_score(y,P[k]):.3f}")
rng=np.random.default_rng(42)
def gain(a,b,n=1000):
    g=[]
    for _ in range(n):
        i=rng.integers(0,len(y),len(y))
        if y[i].min()!=y[i].max(): g.append(roc_auc_score(y[i],P[a][i])-roc_auc_score(y[i],P[b][i]))
    return np.mean(g),*np.percentile(g,[2.5,97.5])
def auc_ci(a,n=1000):
    g=[]
    for _ in range(n):
        i=rng.integers(0,len(y),len(y))
        if y[i].min()!=y[i].max(): g.append(roc_auc_score(y[i],P[a][i]))
    return np.percentile(g,[2.5,97.5])
print("\nAUC 95% CI")
for k in ["S|Logistic","S+|Random forest","T Review text (TF-IDF)|Logistic regression","T Review embeddings (MiniLM)|Logistic (elastic net)"]:
    lo,hi=auc_ci(k); print(f"{k:55s} {roc_auc_score(y,P[k]):.3f} [{lo:.3f}, {hi:.3f}]")
print("\nPaired gains")
for a,b in [("T Review text (TF-IDF)|Logistic regression","S|Logistic"),("T Review embeddings (MiniLM)|Logistic (elastic net)","S|Logistic"),
            ("A + review embeddings|Logistic (elastic net)","A Studio facts|Random forest"),("A + review sentiment|Feed-forward NN (MLP)","A Studio facts|Random forest")]:
    m,lo,hi=gain(a,b); print(f"{a[:40]:40s} vs {b[:30]:30s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
