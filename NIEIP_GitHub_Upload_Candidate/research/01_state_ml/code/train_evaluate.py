"""NIEIP phase 5: retrospective, fixed-spec, one-year-ahead regression."""
from pathlib import Path
import argparse,hashlib,json,sqlite3,platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression,Ridge,ElasticNet
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import joblib

SEED=42
TARGETS=['level','change']
FEATURES={
 'ICT_plus_history':['log_ntl','log_population','log_voice_density','log_internet_density'],
 'history_population':['log_ntl','log_population']
}
MODELS=['Persistence','Linear Regression','Ridge Regression','Elastic Net','Random Forest','Gradient Boosting']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load_panel(db):
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as con:
        release=con.execute("SELECT data_release_id FROM data_release WHERE status='VALIDATED'").fetchall()
        assert len(release)==1
        obs=pd.read_sql_query("""SELECT o.geo_id,g.name AS state,CAST(o.period_id AS INTEGER) AS year,o.indicator_id,o.value,o.series_vintage
        FROM observation o JOIN geography g ON g.geo_id=o.geo_id
        WHERE o.geo_level='STATE' AND o.data_release_id=? AND o.quality='VALID'""",con,params=(release[0][0],))
    panel=obs.pivot(index=['geo_id','state','year'],columns='indicator_id',values='value').reset_index().sort_values(['geo_id','year'])
    assert len(panel)==259 and panel.geo_id.nunique()==37 and set(panel.year)==set(range(2018,2025))
    assert not panel.duplicated(['geo_id','year']).any()
    panel['log_ntl']=np.log1p(panel.state_ntl_mean)
    panel['log_population']=np.log(panel.state_population)
    panel['log_voice_density']=np.log1p(panel.state_voice_density)
    panel['log_internet_density']=np.log1p(panel.state_internet_density)
    panel['target_year']=panel.groupby('geo_id').year.shift(-1)
    panel['target_log_ntl']=panel.groupby('geo_id').log_ntl.shift(-1)
    panel['target_change']=panel.target_log_ntl-panel.log_ntl
    frame=panel.dropna(subset=['target_log_ntl']).copy()
    frame['target_year']=frame.target_year.astype(int)
    assert len(frame)==222 and (frame.target_year==frame.year+1).all()
    assert np.isfinite(frame[FEATURES['ICT_plus_history']+['target_log_ntl','target_change']]).all().all()
    return release[0][0],frame
def estimator(model):
    if model=='Linear Regression': return make_pipeline(StandardScaler(),LinearRegression())
    if model=='Ridge Regression': return make_pipeline(StandardScaler(),Ridge(alpha=1.0))
    if model=='Elastic Net': return make_pipeline(StandardScaler(),ElasticNet(alpha=.01,l1_ratio=.5,max_iter=10000))
    if model=='Random Forest': return RandomForestRegressor(n_estimators=200,max_depth=5,min_samples_leaf=3,random_state=SEED,n_jobs=1)
    if model=='Gradient Boosting': return GradientBoostingRegressor(n_estimators=100,max_depth=2,learning_rate=.05,min_samples_leaf=3,random_state=SEED)
    raise ValueError(model)
def actual(df,target): return df['target_log_ntl' if target=='level' else 'target_change'].to_numpy()
def fit_predict(model,target,features,train,test):
    if model=='Persistence':
        return test.log_ntl.to_numpy() if target=='level' else np.zeros(len(test)),None
    m=estimator(model);m.fit(train[features],actual(train,target))
    return m.predict(test[features]),m
def scores(y,p):
    return {'mae':float(mean_absolute_error(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p))),'r2':float(r2_score(y,p))}
def run(db,out):
    out.mkdir(parents=True,exist_ok=False)
    release,frame=load_panel(db);frame.to_csv(out/'Training_Frame_Private.csv',index=False)
    predictions=[];fold_rows=[];splits=[]
    # Pre-selection on expanding years 2021–2023; untouched 2024 chronological test.
    for year in [2021,2022,2023,2024]:
        train=frame[frame.target_year<year];test=frame[frame.target_year==year]
        design='temporal_validation' if year<2024 else 'temporal_holdout'
        splits.append((design,str(year),train,test))
    # Joint temporal+spatial holdout, no future rows and no training records of held-out states.
    # GroupKFold deterministic assignment over the 37 final-year states.
    final=frame[frame.target_year==2024].reset_index(drop=True)
    for j,(_,idx) in enumerate(GroupKFold(n_splits=5).split(final,groups=final.geo_id),1):
        test=final.iloc[idx];train=frame[(frame.target_year<2024)&(~frame.geo_id.isin(test.geo_id))]
        splits.append(('spatiotemporal_holdout',f'2024-G{j}',train,test))
    for design,fold,train,test in splits:
        assert train.target_year.max()<test.target_year.min()
        if design=='spatiotemporal_holdout': assert set(train.geo_id).isdisjoint(test.geo_id)
        fold_rows.append(dict(design=design,fold=fold,train_n=len(train),test_n=len(test),train_target_min=train.target_year.min(),train_target_max=train.target_year.max(),test_target_year=test.target_year.iloc[0],train_states=train.geo_id.nunique(),test_states=test.geo_id.nunique(),test_geo_ids=';'.join(sorted(test.geo_id.unique()))))
        for target in TARGETS:
            for feature_set,features in FEATURES.items():
                for model in MODELS:
                    pred,_=fit_predict(model,target,features,train,test)
                    for (_,row),p in zip(test.iterrows(),pred):
                        y=row.target_log_ntl if target=='level' else row.target_change
                        predictions.append(dict(design=design,fold=fold,target=target,feature_set=feature_set,model=model,geo_id=row.geo_id,state=row.state,feature_year=int(row.year),target_year=int(row.target_year),train_target_max=int(train.target_year.max()),actual=y,predicted=float(p),current_log_ntl=row.log_ntl))
    pd.DataFrame(fold_rows).to_csv(out/'Fold_Manifest.csv',index=False)
    p=pd.DataFrame(predictions)
    p.to_csv(out/'Holdout_Predictions_Private.csv',index=False)
    keys=['design','target','feature_set','model']
    def summarize(groupkeys):
        return pd.DataFrame([{**dict(zip(groupkeys,k)), 'n':len(d),**scores(d.actual,d.predicted)} for k,d in p.groupby(groupkeys,sort=True)])
    metrics=summarize(keys);metrics.to_csv(out/'Model_Comparison.csv',index=False)
    summarize(keys+['fold']).to_csv(out/'Fold_Metrics.csv',index=False)
    decisions=[]
    for target in TARGETS:
        pre=metrics[(metrics.design=='temporal_validation')&(metrics.target==target)&(metrics.feature_set=='ICT_plus_history')]
        # Candidate is best non-baseline model based ONLY on pre-2024 pooled validation RMSE.
        candidate=pre[pre.model!='Persistence'].sort_values(['rmse','model']).iloc[0].model
        d={'target':target,'candidate':candidate,'selection':'minimum pooled validation RMSE 2021–2023; fixed specifications','threshold_pct':5}
        for design in ['temporal_validation','temporal_holdout','spatiotemporal_holdout']:
            q=metrics[(metrics.design==design)&(metrics.target==target)&(metrics.feature_set=='ICT_plus_history')].set_index('model')
            baseline=float(q.loc['Persistence','rmse']);cand=float(q.loc[candidate,'rmse'])
            d[design+'_baseline_rmse']=baseline;d[design+'_candidate_rmse']=cand
            d[design+'_improvement_pct']=100*(baseline-cand)/baseline
            history=metrics[(metrics.design==design)&(metrics.target==target)&(metrics.feature_set=='history_population')&(metrics.model==candidate)].iloc[0]
            d[design+'_no_ict_rmse']=float(history.rmse)
        d['ml_gate_pass']=bool(all(d[x+'_improvement_pct']>=5 for x in ['temporal_validation','temporal_holdout','spatiotemporal_holdout']))
        d['recommended_for_private_demo']=candidate if d['ml_gate_pass'] else 'Persistence'
        d['deployment_status']='EXPERIMENTAL: historical only; no live forecast'
        decisions.append(d)
        # Save pre-holdout candidate for forensic replay, never pass as production artifact.
        train=frame[frame.target_year<2024];test=frame[frame.target_year==2024]
        _,model=fit_predict(candidate,target,FEATURES['ICT_plus_history'],train,test)
        path=out/f'Experimental_{target}_candidate.joblib';joblib.dump(model,path)
        d['candidate_artifact_sha256']=sha(path)
    pd.DataFrame(decisions).to_csv(out/'Model_Selection_Gate.csv',index=False)
    info={'release_id':release,'phase04_db_sha256':sha(db),'state_year_rows':259,'paired_samples':len(frame),'feature_years':[2018,2023],'target_years':[2019,2024],'models':MODELS,'feature_sets':FEATURES,'target_definitions':{'level':'log1p(next annual mean VIIRS NTL radiance)','change':'log1p(next radiance) minus log1p(current radiance)'},'scoring_units':'log1p radiance units, not GDP or percentage change','random_seed':SEED,'prediction_rows':len(p),'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__,'joblib':joblib.__version__},'decision':decisions}
    (out/'Model_Run_Manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--db',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);a=parser.parse_args();run(a.db,a.out)
