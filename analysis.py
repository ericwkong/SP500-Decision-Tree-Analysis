"""Predict next-month S&P 500 direction. Run from this project's root."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score, confusion_matrix, ConfusionMatrixDisplay

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; FIG=ROOT/'figures'; RES=ROOT/'results'
for p in (DATA,FIG,RES): p.mkdir(exist_ok=True)
# The source snapshot contains month-end observations manually transcribed from
# the two public historical tables cited in README.md; no network is needed.
rows=[]
for line in (DATA/'source_monthly.txt').read_text().splitlines():
    if not line.strip() or line.startswith('#'): continue
    year, values=line.split(':'); closes,vix=values.split(';')
    closes=list(map(float,closes.split())); vix=list(map(float,vix.split()))
    assert len(closes)==len(vix)==12
    for month,(close,vol) in enumerate(zip(closes,vix),1):
        rows.append((pd.Period(f'{year}-{month:02d}',freq='M'),close,vol))
raw=pd.DataFrame(rows,columns=['month','sp500_close','vix_close']).set_index('month').sort_index()
assert len(raw)==192 and raw.index.is_unique and raw.index.equals(pd.period_range('2010-01','2025-12',freq='M'))
assert raw.notna().all().all() and (raw>0).all().all()
raw.to_csv(DATA/'market_monthly.csv')
# All features are known at month-end t. The target is realized in month t+1.
df=raw.copy()
df['return_1m']=df.sp500_close.pct_change()*100
df['return_3m']=df.sp500_close.pct_change(3)*100
df['return_6m']=df.sp500_close.pct_change(6)*100
df['volatility_3m']=df.return_1m.rolling(3).std()
df['vix_change']=df.vix_close.diff()
df['next_return']=df.return_1m.shift(-1)
df['target_month']=df.index+1
features=['return_1m','return_3m','return_6m','volatility_3m','vix_close','vix_change']
# Drop warm-up rows and the final row without an observed next-month return BEFORE labeling.
df=df.dropna(subset=features+['next_return']).copy()
df['target']=(df.next_return>0).astype(int)
assert len(df)==185
train=df[df.target_month < pd.Period('2023-01',freq='M')]
test=df[df.target_month >= pd.Period('2023-01',freq='M')]
X_train,y_train=train[features],train.target
X_test,y_test=test[features],test.target
# Hyperparameter selection only on training observations, with forward validation.
search=GridSearchCV(DecisionTreeClassifier(random_state=42,min_samples_leaf=10),{'max_depth':[1,2,3,4]},cv=TimeSeriesSplit(n_splits=4,gap=1),scoring='accuracy',refit=True)
search.fit(X_train,y_train)
model=search.best_estimator_
baseline=DummyClassifier(strategy='most_frequent').fit(X_train,y_train)
pred=model.predict(X_test); base=baseline.predict(X_test)

def metrics(name,model,p):
    return {'model':name,'train_accuracy':model.score(X_train,y_train),'test_accuracy':accuracy_score(y_test,p),'precision_up':precision_score(y_test,p,zero_division=0),'recall_up':recall_score(y_test,p,zero_division=0),'f1_up':f1_score(y_test,p,zero_division=0),'balanced_accuracy':balanced_accuracy_score(y_test,p)}
m=pd.DataFrame([metrics('Decision tree',model,pred),metrics('Majority baseline',baseline,base)])
m.to_csv(RES/'metrics.csv',index=False)
cv=pd.DataFrame(search.cv_results_)[['param_max_depth','mean_test_score','std_test_score']]
cv.to_csv(RES/'validation.csv',index=False)
results=test.copy(); results['predicted']=pred; results['baseline_predicted']=base
results['p_up']=model.predict_proba(X_test)[:,list(model.classes_).index(1)]
# Extract the actual split path for each test example.
paths=model.decision_path(X_test)
def path_for(i):
    checks=[]
    for node in paths.indices[paths.indptr[i]:paths.indptr[i+1]]:
        j=model.tree_.feature[node]
        if j<0: continue
        val=X_test.iloc[i,j]; threshold=model.tree_.threshold[node]
        checks.append(f'{features[j]}={val:.2f} {"<=" if val<=threshold else ">"} {threshold:.2f}')
    return '; '.join(checks)
results['decision_path']=[path_for(i) for i in range(len(results))]
results.to_csv(RES/'test_predictions.csv')
errors=results[results.target!=results.predicted].copy()
errors['abs_return']=errors.next_return.abs()
# Largest absolute realized returns among errors; include both error types if available.
ranked=errors.sort_values('abs_return',ascending=False)
chosen=[]
for actual in (0,1):
    candidates=ranked[ranked.target==actual]
    if len(candidates): chosen.append(candidates.index[0])
for idx in ranked.index:
    if len(chosen)>=5: break
    if idx not in chosen: chosen.append(idx)
selected=ranked.loc[chosen].sort_values('abs_return',ascending=False)
assert len(selected)==5
selected.to_csv(RES/'five_errors.csv')
importance=pd.Series(model.feature_importances_,index=features,name='importance').sort_values(ascending=False)
importance.to_csv(RES/'feature_importance.csv')
df.to_csv(DATA/'model_dataset.csv')
(RES/'tree_rules.txt').write_text(export_text(model,feature_names=features))
# Visualizations: separate figures, no raw data redistribution to public repo.
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
def save(name):
    plt.tight_layout(); plt.savefig(FIG/name,dpi=200,bbox_inches='tight'); plt.close()
plt.figure(figsize=(10,4.5)); plt.plot(raw.index.to_timestamp('M'),raw.sp500_close); plt.axvline(pd.Timestamp('2023-01-01'),ls='--',color='gray',label='Test outcomes begin'); plt.title('S&P 500 month-end closing levels, 2010–2025'); plt.ylabel('Index points'); plt.legend(frameon=False); save('01_market_history.png')
plt.figure(figsize=(7,4.5)); vals=m.test_accuracy*100; bars=plt.bar(m.model,vals); plt.bar_label(bars,fmt='%.1f%%',padding=3); plt.ylim(0,100); plt.ylabel('Test accuracy (%)'); plt.title('Decision tree versus majority-class baseline'); save('02_accuracy.png')
fig,ax=plt.subplots(figsize=(6,5)); ConfusionMatrixDisplay(confusion_matrix(y_test,pred,labels=[0,1]),display_labels=['Flat/down','Up']).plot(ax=ax,cmap='Blues',colorbar=False); ax.set_title('Held-out confusion matrix (2023–2025)'); save('03_confusion_matrix.png')
plt.figure(figsize=(8,4.5)); importance.sort_values().plot.barh(); plt.xlabel('Impurity-based importance'); plt.title('Which inputs did the tree use?'); save('04_feature_importance.png')
plt.figure(figsize=(12,6)); plot_tree(model,feature_names=features,class_names=['Flat/down','Up'],filled=True,rounded=True,fontsize=9); plt.title('Trained decision tree'); save('05_decision_tree.png')
print('raw',len(raw),'model',len(df),'train',len(train),'test',len(test),'train counts',y_train.value_counts().to_dict(),'test counts',y_test.value_counts().to_dict())
print('CV\n',cv.to_string(index=False)); print('best',search.best_params_); print(m.to_string(index=False)); print('matrix',confusion_matrix(y_test,pred,labels=[0,1])); print('errors',len(errors)); print(importance.to_string()); print(selected[['target_month','target','predicted','next_return','p_up','decision_path']].to_string()); print(export_text(model,feature_names=features))
