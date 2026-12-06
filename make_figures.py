import numpy as np, pandas as pd, seaborn as sns, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,precision_score,recall_score,ConfusionMatrixDisplay,RocCurveDisplay
import os
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)), "images") + "/"
os.makedirs(OUT, exist_ok=True)
RS=42
sns.set_theme(style="whitegrid", font_scale=0.95)
C0, C1 = "#c0504d", "#2e75b6"
pal={0:C0,1:C1}
def save(n): plt.tight_layout(); plt.savefig(OUT+n, dpi=130, bbox_inches="tight"); plt.close()

df=sns.load_dataset("titanic")
# missing
miss=(df.isna().mean()*100).sort_values(ascending=False); miss=miss[miss>0]
print(miss.round(1))
fig,ax=plt.subplots(figsize=(6,2.6))
ax.barh(miss.index[::-1], miss.values[::-1], color=["#999"]*(len(miss)-3)+["#e3a33b","#e3a33b","#c0504d"][-3:] if False else "#7f8c9a")
for i,v in enumerate(miss.values[::-1]): ax.text(v+1,i,f"{v:.1f}%",va="center",fontsize=9)
ax.set_xlim(0,90); ax.set_xlabel("Missing values (%)"); ax.set_title("Missing values per column")
save("missing_values.png")
# target
vc=df.survived.value_counts()
fig,ax=plt.subplots(figsize=(4.5,3))
ax.bar(["Did not survive (0)","Survived (1)"],vc.values,color=[C0,C1])
for i,v in enumerate(vc.values): ax.text(i,v+8,f"{v} ({v/len(df):.1%})",ha="center")
ax.set_ylim(0,620); ax.set_ylabel("Passengers"); ax.set_title("Target: survived")
save("target_distribution.png")
# eda
fig,axes=plt.subplots(1,3,figsize=(14,3.6))
sns.barplot(data=df,x="sex",y="survived",ax=axes[0],color=C1); axes[0].set_title("Survival rate by sex")
sns.barplot(data=df,x="pclass",y="survived",ax=axes[1],color=C1); axes[1].set_title("Survival rate by passenger class")
sns.histplot(data=df,x="age",hue="survived",bins=30,ax=axes[2],palette=pal); axes[2].set_title("Age distribution by outcome")
for a in axes[:2]: a.set_ylabel("Survival rate")
save("eda_overview.png")

df["has_deck"]=df.deck.notna().astype(int)
drop=["alive","class","embark_town","who","adult_male","deck","alone"]
X=df.drop(columns=drop+["survived"]); y=df.survived
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=RS)
def add_features(X):
    X=X.copy(); X["family_size"]=X.sibsp+X.parch+1
    X["is_alone"]=(X.family_size==1).astype(int)
    X["fare_per_person"]=np.log1p(X.fare/X.family_size); return X
fe=FunctionTransformer(add_features)
tmp=add_features(Xtr).assign(survived=ytr)
# engineered features
fig,axes=plt.subplots(1,3,figsize=(14,3.6))
g=tmp.groupby("family_size").survived.agg(["mean","count"])
axes[0].bar(g.index.astype(str),g["mean"],color=C1)
for i,(m,c) in enumerate(zip(g["mean"],g["count"])): axes[0].text(i,m+0.02,f"n={c}",ha="center",fontsize=7)
axes[0].set_title("Survival rate by family_size"); axes[0].set_ylabel("Survival rate"); axes[0].set_xlabel("family_size"); axes[0].set_ylim(0,1)
a=tmp.groupby("is_alone").survived.mean()
axes[1].bar(["With family (0)","Alone (1)"],a.values,color=[C1,C0])
for i,v in enumerate(a.values): axes[1].text(i,v+0.02,f"{v:.0%}",ha="center")
axes[1].set_ylim(0,0.7); axes[1].set_title("Survival rate by is_alone")
sns.histplot(data=tmp,x="fare_per_person",hue="survived",bins=30,ax=axes[2],palette=pal,stat="density",common_norm=False,element="step")
axes[2].set_title("log1p(fare / family_size) by outcome"); axes[2].set_xlabel("fare_per_person")
save("engineered_features.png")
print(a, g)

num=["age","fare_per_person","family_size","sibsp","parch"]; cat=["sex","embarked","pclass"]; bn=["is_alone","has_deck"]
pre=ColumnTransformer([("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())]),num),
 ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),cat),
 ("bin","passthrough",bn)])
mk=lambda m: Pipeline([("features",fe),("preprocess",pre),("model",m)])
models={"Baseline (Dummy)":DummyClassifier(strategy="most_frequent"),
 "Logistic Regression":LogisticRegression(max_iter=1000,random_state=RS),
 "Random Forest":RandomForestClassifier(n_estimators=300,max_depth=6,min_samples_leaf=3,random_state=RS)}
fitted,rows={},[]
for n,m in models.items():
    p=mk(m).fit(Xtr,ytr); fitted[n]=p; pr=p.predict(Xte); pb=p.predict_proba(Xte)[:,1]
    rows.append(dict(Model=n,Accuracy=accuracy_score(yte,pr),Precision=precision_score(yte,pr,zero_division=0),Recall=recall_score(yte,pr),F1=f1_score(yte,pr),**{"ROC-AUC":roc_auc_score(yte,pb)}))
res=pd.DataFrame(rows).set_index("Model").round(3); print(res)
print(list(fitted["Logistic Regression"].named_steps["preprocess"].get_feature_names_out()))
# confusion
fig,axes=plt.subplots(1,3,figsize=(14,3.8))
for ax,(n,p) in zip(axes,fitted.items()):
    ConfusionMatrixDisplay.from_estimator(p,Xte,yte,ax=ax,colorbar=False,cmap="Blues",display_labels=["Died (0)","Survived (1)"]); ax.set_title(n); ax.grid(False)
save("confusion_matrices.png")
# roc
fig,ax=plt.subplots(figsize=(5,4.2))
for (n,p),c in zip(fitted.items(),["#999",C1,"#e3a33b"]): RocCurveDisplay.from_estimator(p,Xte,yte,ax=ax,name=n,curve_kwargs=dict(color=c))
ax.plot([0,1],[0,1],"k:",lw=0.8); ax.set_title("ROC curves (test set)")
save("roc_curves.png")
# model comparison
ax=res[["Accuracy","Precision","Recall","F1","ROC-AUC"]].T.plot.bar(figsize=(10,4),rot=0,ylim=(0,1.05),color=["#999",C1,"#e3a33b"])
for c in ax.containers: ax.bar_label(c,fmt="%.2f",fontsize=7)
ax.set_title("Test set performance"); ax.legend(loc="upper left",fontsize=8,ncol=3)
save("model_comparison.png")
# coefs / importances
lr=fitted["Logistic Regression"]; names=lr.named_steps["preprocess"].get_feature_names_out()
co=pd.Series(lr.named_steps["model"].coef_[0],index=names).sort_values()
fig,axes=plt.subplots(1,2,figsize=(13,4.6))
axes[0].barh(co.index,co.values,color=[C0 if v<0 else C1 for v in co.values]); axes[0].axvline(0,color="k",lw=0.8)
axes[0].set_title("Logistic Regression coefficients")
rf=fitted["Random Forest"]; im=pd.Series(rf.named_steps["model"].feature_importances_,index=names).sort_values()
axes[1].barh(im.index,im.values,color="#e3a33b"); axes[1].set_title("Random Forest feature importances")
save("feature_effects.png")
print(co.round(3)); print(im.round(3))
# CV
cv=StratifiedKFold(5,shuffle=True,random_state=RS); sc=["accuracy","f1","roc_auc"]
cvr={}
for n,m in models.items():
    s=cross_validate(mk(m),Xtr,ytr,cv=cv,scoring=sc); cvr[n]={k:(s[f"test_{k}"].mean(),s[f"test_{k}"].std()) for k in sc}
for n,v in cvr.items(): print(n,{k:(round(a,3),round(b,3)) for k,(a,b) in v.items()})
fig,ax=plt.subplots(figsize=(8,3.8)); w=0.27
for i,(n,c) in enumerate(zip(cvr,["#999",C1,"#e3a33b"])):
    m=[cvr[n][k][0] for k in sc]; s=[cvr[n][k][1] for k in sc]
    b=ax.bar(np.arange(3)+(i-1)*w,m,w,yerr=s,capsize=3,label=n,color=c); ax.bar_label(b,fmt="%.2f",fontsize=7,padding=2)
ax.set_xticks(range(3)); ax.set_xticklabels(["Accuracy","F1","ROC-AUC"]); ax.set_ylim(0,1.05)
ax.set_title("Stratified 5-fold CV on training set (mean ± std)"); ax.legend(fontsize=8,loc="upper left",ncol=3)
save("cv_results.png")
# ablation
raw=ColumnTransformer([("num",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),["age","fare","sibsp","parch"]),
 ("cat",Pipeline([("i",SimpleImputer(strategy="most_frequent")),("o",OneHotEncoder(handle_unknown="ignore"))]),cat)])
ab={}
for n,p in {"Raw features":Pipeline([("p",raw),("m",LogisticRegression(max_iter=1000,random_state=RS))]),"Engineered features":mk(LogisticRegression(max_iter=1000,random_state=RS))}.items():
    s=cross_validate(p,Xtr,ytr,cv=cv,scoring=sc); ab[n]={k:s[f"test_{k}"].mean() for k in sc}
ab=pd.DataFrame(ab).T; print(ab.round(3))
ax=ab.T.plot.bar(figsize=(7,3.6),rot=0,color=["#7f8c9a",C1],ylim=(0.6,0.9))
for c in ax.containers: ax.bar_label(c,fmt="%.3f",fontsize=8)
ax.set_xticklabels(["Accuracy","F1","ROC-AUC"]); ax.set_title("Ablation: Logistic Regression, 5-fold CV"); ax.legend(fontsize=8)
save("ablation.png")
