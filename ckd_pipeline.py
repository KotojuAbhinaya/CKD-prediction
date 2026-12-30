import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, shap, xgboost, json
from sklearn.model_selection import *
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression as LR
from sklearn.tree import DecisionTreeClassifier as DT, plot_tree
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.metrics import *
df=pd.read_csv('kidney_disease.csv').drop(columns='id')
for c in df.select_dtypes('object'): df[c]=df[c].str.strip().replace({'?':np.nan,'':np.nan})
for c in ['pcv','wc','rc']: df[c]=pd.to_numeric(df[c],errors='coerce')
y=(df.pop('classification')=='ckd').astype(int); X=df
disc=['sg','al','su']; num='age bp bgr bu sc sod pot hemo pcv wc rc'.split(); nom=[c for c in X if c not in disc+num]
def pre(): return ColumnTransformer([('d',Pipeline([('i',SimpleImputer(strategy='most_frequent')),('s',StandardScaler())]),disc),('n',Pipeline([('i',SimpleImputer(strategy='median')),('s',StandardScaler())]),num),('c',Pipeline([('i',SimpleImputer(strategy='most_frequent')),('o',OneHotEncoder(drop='if_binary',sparse_output=False,handle_unknown='ignore'))]),nom)],verbose_feature_names_out=False)
M={'Logistic Regression':(LR(max_iter=10000,random_state=42),{'C':[.01,.1,1,10,100,1000,10000]}),
'Decision Tree':(DT(random_state=42),{'criterion':['gini','entropy'],'max_depth':[2,3,4,5,8,None],'min_samples_leaf':[1,2,5]}),
'Random Forest':(RF(random_state=42),{'n_estimators':[100,300],'max_depth':[None,5,10],'min_samples_leaf':[1,2]}),
'SVM (RBF)':(SVC(probability=True,random_state=42),{'C':[.1,1,10,100],'gamma':['scale',.01,.1]}),
'k-NN':(KNN(),{'n_neighbors':[3,5,7,9],'weights':['uniform','distance']}),
'XGBoost':(xgboost.XGBClassifier(random_state=42,eval_metric='logloss'),{'n_estimators':[100,300],'max_depth':[2,3,5],'learning_rate':[.05,.1]})}
Xd,Xt,yd,yt=train_test_split(X,y,test_size=.15,stratify=y,random_state=42)
cv=StratifiedKFold(5,shuffle=True,random_state=42)
def wil(k,n,z=1.96):
    p=k/n;d=1+z*z/n;c=(p+z*z/2/n)/d;h=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/d; return (round(100*(c-h),1),round(100*min(1,c+h),1))
fit={}
for n,(m,g) in M.items():
    gs=GridSearchCV(Pipeline([('p',pre()),('m',m)]),{'m__'+k:v for k,v in g.items()},scoring='f1',cv=cv,n_jobs=-1)
    r=cross_validate(gs,Xd,yd,cv=cv,scoring=['accuracy','precision','recall','f1','roc_auc'])
    print(n,'CV',[f"{r['test_'+s].mean():.4f}±{r['test_'+s].std():.4f}" for s in ['accuracy','precision','recall','f1','roc_auc']])
    gs.fit(Xd,yd); fit[n]=gs.best_estimator_; p=gs.predict(Xt); s=gs.predict_proba(Xt)[:,1]
    tn,fp,fn,tp=confusion_matrix(yt,p).ravel()
    print(' TEST',[round(f(yt,p),4) for f in (accuracy_score,precision_score,recall_score,f1_score)],round(roc_auc_score(yt,s),4),'fn',fn,'fp',fp,gs.best_params_,'CIacc',wil(tp+tn,60),'CIrec',wil(tp,tp+fn),'CIprec',wil(tp,tp+fp))
# missingness
miss=X.isna(); print('mean missing', miss.sum(1).groupby(y).mean().to_dict())
for n,m in [('LR',LR(max_iter=10000)),('RF',RF(random_state=42))]:
    Z=miss.astype(int); r=cross_validate(m,Z.loc[Xd.index],yd,cv=cv,scoring=['accuracy','f1','roc_auc']); m.fit(Z.loc[Xd.index],yd)
    p=m.predict(Z.loc[Xt.index]); print('MISS',n,{k:(round(v.mean(),4),round(v.std(),4)) for k,v in r.items() if 'test' in k},'test',accuracy_score(yt,p),f1_score(yt,p),roc_auc_score(yt,m.predict_proba(Z.loc[Xt.index])[:,1]))
print((miss.groupby(y).mean()*100).round(1).T.to_string())
plt.rcParams.update({'savefig.dpi':250,'savefig.bbox':'tight'})
C=df[disc+num].assign(CKD=y).corr(); fig,a=plt.subplots(figsize=(8,7)); im=a.imshow(C,cmap='coolwarm',vmin=-1,vmax=1)
a.set_xticks(range(len(C)),C.columns,rotation=90);a.set_yticks(range(len(C)),C.columns)
for i in range(len(C)):
    for j in range(len(C)): a.text(j,i,f'{C.values[i,j]:.2f}',ha='center',va='center',fontsize=6)
fig.colorbar(im,shrink=.8);plt.savefig('f2.png');plt.close()
fig,ax=plt.subplots(2,3,figsize=(11,6))
for a,(c,t) in zip(ax.flat,[('age','Age (years)'),('bp','Blood pressure (mm Hg)'),('hemo','Haemoglobin (g/dL)'),('sc','Serum creatinine (mg/dL)'),('bgr','Blood glucose random (mg/dL)'),('bu','Blood urea (mg/dL)')]):
    b=np.histogram_bin_edges(df[c].dropna(),25)
    for k,l in [(0,'0 = not CKD'),(1,'1 = CKD')]: a.hist(df[c][y==k].dropna(),bins=b,alpha=.6,label=l)
    a.set_xlabel(t);a.set_ylabel('Count')
ax[0,0].legend();fig.tight_layout();plt.savefig('f3.png');plt.close()
fig,a=plt.subplots(figsize=(6,5))
for (n,m),ls in zip(fit.items(),['-','--','-.',':','-','--']): RocCurveDisplay.from_estimator(m,Xt,yt,ax=a,name=n,linestyle=ls)
a.set_xlim(-.005,.15);a.set_ylim(.85,1.005);plt.savefig('f4.png');plt.close()
t=fit['Decision Tree']; names=list(t['p'].get_feature_names_out()); tree=t['m']
fig,a=plt.subplots(figsize=(15,7)); ann=plot_tree(tree,max_depth=3,feature_names=names,class_names=['not CKD','CKD'],filled=False,impurity=False,fontsize=10,ax=a)
import re
stats={}
for key,cols in [('d',disc),('n',num)]:
    s=t['p'].named_transformers_[key]['s']; stats.update({c:(s.mean_[i],s.scale_[i]) for i,c in enumerate(cols)})
for o in ann:
    s=o.get_text(); m=re.match(r'(\S+) <= (-?[\d.]+)',s)
    if m:
        f=m[1]
        # exact threshold from the tree
        for i,fe in enumerate(tree.tree_.feature):
            th=tree.tree_.threshold[i]
            if fe>=0 and names[fe]==f and abs(th-float(m[2]))<6e-4:
                v=th*stats[f][1]+stats[f][0] if f in stats else th
                new=f'{f} <= {v:.3f}' if f=='sg' else (f'{f} <= {v:.2f}' if f in stats else f'{f.rsplit("_",1)[0]} = no')
                s=s.replace(m[0],new);break
        o.set_text(s);print('NODE',s.replace('\n',' | '))
plt.savefig('f5.png');plt.close()
fig,ax=plt.subplots(1,2,figsize=(12,5))
for a,n in zip(ax,['Decision Tree','Random Forest']):
    s=pd.Series(fit[n]['m'].feature_importances_,index=names).sort_values().tail(10); a.barh(s.index,s.values);a.set_title(n);a.set_xlabel('Importance');print(n,s[::-1].round(3).to_dict())
fig.tight_layout();plt.savefig('f6.png');plt.close()
rf=fit['Random Forest'];Z=pd.DataFrame(rf['p'].transform(Xt),columns=names)
sv=shap.TreeExplainer(rf['m']).shap_values(Z); sv=sv[1] if isinstance(sv,list) else (sv[:,:,1] if sv.ndim==3 else sv)
print('SHAP',pd.Series(np.abs(sv).mean(0),index=names).sort_values(ascending=False).head(10).round(4).to_dict())
shap.summary_plot(sv,Z,show=False,max_display=12);plt.savefig('f7.png');plt.close()
print('LRcoef',pd.Series(fit['Logistic Regression']['m'].coef_[0],index=names).sort_values(key=abs,ascending=False).head(10).round(2).to_dict())
