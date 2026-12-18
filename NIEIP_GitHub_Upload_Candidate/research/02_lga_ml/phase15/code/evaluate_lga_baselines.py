"""Phase 15: candidate history-only / geography regression. No ICT or GDP prediction."""
from pathlib import Path
import json,hashlib,math,platform
import numpy as np,pandas as pd,sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base=Path(__file__).resolve().parents[1];root=base.parent;out=base/'output';ev=base/'evidence'
src=root/'phase14/output/Nigeria_LGA_NTL_Within_Version_Change_Candidate.csv'
geo=root/'phase14/output/Nigeria_LGA_NTL_2018_2024_Candidate.geojson'
orig=root/'phase13/intake/Nigeria_LGA_VIIRS_NTL_2018_2024_Candidate.csv'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pairs=pd.read_csv(src);p=pd.read_csv(orig)
assert len(p)==5418 and len(pairs)==3870 and not pairs.duplicated(['boundary_id','to_year']).any()
assert set(pairs.to_year)=={2019,2020,2021,2023,2024} and (pairs.groupby('to_year').size()==774).all()
assert (pairs.to_year-pairs.from_year==1).all() and (pairs.status=='CANDIDATE_WITHIN_VERSION_ONLY').all()
matched=p.rename(columns={'year':'from_year','mean':'from_mean','count':'from_pixel_count','collection_id':'from_collection'})[['boundary_id','from_year','from_mean','from_pixel_count','from_collection']]
df=pairs.merge(matched,on=['boundary_id','from_year'],validate='one_to_one')
target=p.rename(columns={'year':'to_year','mean':'to_mean','collection_id':'to_collection'})[['boundary_id','to_year','to_mean','to_collection']]
df=df.merge(target,on=['boundary_id','to_year'],validate='one_to_one')
assert np.allclose(df.previous_mean,df.from_mean,rtol=1e-12,atol=1e-12) and np.allclose(df.current_mean,df.to_mean,rtol=1e-12,atol=1e-12)
assert (df.from_collection==df.to_collection).all() and (df.from_pixel_count>0).all()
# Geography derived only from static 2022 polygons, not administrative crosswalk or target.
def coords(g):
 polys=[g['coordinates']] if g['type']=='Polygon' else g['coordinates']
 return np.asarray([q[:2] for poly in polys for ring in poly for q in ring])
features=[]
for f in json.loads(geo.read_text())['features']:
 q=coords(f['geometry']);lo=q.min(axis=0);hi=q.max(axis=0);mid=(lo+hi)/2
 features.append({'boundary_id':f['properties']['boundary_id'],'bbox_mid_lon':mid[0],'bbox_mid_lat':mid[1]})
g=pd.DataFrame(features);assert len(g)==774 and g.boundary_id.is_unique
# Contiguous 5 longitude bands, assigned by native geometry rank only. Not official state groups.
g=g.sort_values(['bbox_mid_lon','boundary_id']).reset_index(drop=True)
g['spatial_band']=(np.arange(len(g))*5//len(g))+1
g.to_csv(ev/'LGA_Spatial_Group_Assignment.csv',index=False)
df=df.merge(g,on='boundary_id',validate='many_to_one').sort_values(['to_year','boundary_id']).reset_index(drop=True)
df['lag_log_ntl']=np.log1p(df.previous_mean);df['log_pixel_count']=np.log1p(df.from_pixel_count);df['target_log_ntl']=np.log1p(df.current_mean)
assert np.isfinite(df[['lag_log_ntl','log_pixel_count','target_log_ntl','bbox_mid_lon','bbox_mid_lat']]).all().all()
assert np.allclose(df.target_log_ntl-df.lag_log_ntl,df.delta_log1p,rtol=1e-9,atol=1e-12)
# Fixed model specifications. No optimization on outer holdouts. All features available before target year.
sets={'history':['lag_log_ntl'],'history_geo':['lag_log_ntl','log_pixel_count','bbox_mid_lon','bbox_mid_lat']}
models={'Ridge':lambda:make_pipeline(StandardScaler(),Ridge(alpha=1.0)),
        'Random Forest':lambda:RandomForestRegressor(n_estimators=150,max_depth=7,min_samples_leaf=12,random_state=42,n_jobs=1),
        'Hist Gradient Boosting':lambda:HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1,random_state=42)}
folds=[]
for year in [2021,2023,2024]:
 folds.append(('temporal',f'test_{year}',df.index[df.to_year<year],df.index[df.to_year==year]))
for band in range(1,6):
 folds.append(('spatiotemporal','2024_band_'+str(band),df.index[(df.to_year<2024)&(df.spatial_band!=band)],df.index[(df.to_year==2024)&(df.spatial_band==band)]))
folds.append(('v22_only','test_2024_train_2023',df.index[df.to_year==2023],df.index[df.to_year==2024]))
pred=[];metrics=[];foldmeta=[]
def calc(y,z):return {'mae_log':mean_absolute_error(y,z),'rmse_log':math.sqrt(mean_squared_error(y,z)),'r2_log':r2_score(y,z),'bias_log':float(np.mean(z-y))}
for design,fold,tr,te in folds:
 a,b=df.loc[tr],df.loc[te]; assert a.to_year.max()<b.to_year.min() and not set(tr)&set(te)
 if design=='spatiotemporal':assert not set(a.boundary_id)&set(b.boundary_id)
 foldmeta.append({'design':design,'fold':fold,'train_n':len(a),'test_n':len(b),'train_years':'|'.join(map(str,sorted(a.to_year.unique()))),'test_years':'|'.join(map(str,sorted(b.to_year.unique()))),'train_native_ids':a.boundary_id.nunique(),'test_native_ids':b.boundary_id.nunique(),'shared_native_ids':len(set(a.boundary_id)&set(b.boundary_id))})
 y=b.target_log_ntl.to_numpy()
 def record(model,fs,z):
  clipped=int(np.sum(z<0));z=np.maximum(z,0)
  met=calc(y,z);metrics.append({'design':design,'fold':fold,'model':model,'features':fs,'n':len(b),'clipped_negative_predictions':clipped,**met})
  for i,(_,r) in enumerate(b.iterrows()):
   pred.append({'design':design,'fold':fold,'model':model,'features':fs,'boundary_id':r.boundary_id,'target_year':int(r.to_year),'spatial_band':int(r.spatial_band),'actual_log':y[i],'predicted_log':z[i],'error_log':z[i]-y[i],'actual_mean':r.current_mean,'predicted_mean':np.expm1(z[i])})
 record('Persistence','history',b.lag_log_ntl.to_numpy())
 for m,constructor in models.items():
  for fs,cols in sets.items():
   fitted=constructor().fit(a[cols],a.target_log_ntl)
   record(m,fs,fitted.predict(b[cols]))
 print(design,fold,'train',len(a),'test',len(b),flush=True)
pd.DataFrame(foldmeta).to_csv(ev/'LGA_Validation_Fold_Register.csv',index=False)
m=pd.DataFrame(metrics);m.to_csv(out/'LGA_Baseline_Fold_Metrics.csv',index=False)
pr=pd.DataFrame(pred);assert len(pr)==(774*3+774+774)*7
assert not pr.duplicated(['design','fold','model','features','boundary_id','target_year']).any()
pr.to_csv(out/'LGA_Baseline_Holdout_Predictions.csv',index=False)
# Pooled out-of-sample prediction metrics rather than unweighted average of fold RMSE.
summary=[]
for (design,model,fs),q in pr.groupby(['design','model','features']):
 summary.append({'design':design,'model':model,'features':fs,'n':len(q),**calc(q.actual_log.to_numpy(),q.predicted_log.to_numpy())})
s=pd.DataFrame(summary);bas=s[s.model=='Persistence'][['design','rmse_log','mae_log']].rename(columns={'rmse_log':'persistence_rmse','mae_log':'persistence_mae'})
s=s.merge(bas,on='design');s['delta_rmse_vs_persistence']=s.rmse_log-s.persistence_rmse;s['delta_mae_vs_persistence']=s.mae_log-s.persistence_mae
s.sort_values(['design','rmse_log']).to_csv(out/'LGA_Baseline_Validation_Summary.csv',index=False)
# Prospective promotion gate: all three temporal holdouts, spatial pooled, V22-only; BOTH MAE and RMSE strictly below persistence.
# No gate is equivalent to external deployment acceptance.
gate=[]
for model in models:
 for fs in sets:
  q=s[(s.model==model)&(s.features==fs)]
  dates=m[(m.model==model)&(m.features==fs)&(m.design=='temporal')].merge(m[(m.model=='Persistence')&(m.design=='temporal')][['fold','rmse_log','mae_log']],on='fold',suffixes=('','_base'))
  each=bool(((dates.rmse_log<dates.rmse_log_base)&(dates.mae_log<dates.mae_log_base)).all())
  pooled=bool(((q.delta_rmse_vs_persistence<0)&(q.delta_mae_vs_persistence<0)).all())
  gate.append({'model':model,'features':fs,'all_temporal_folds_both_metrics_better':each,'all_pooled_designs_both_metrics_better':pooled,'passes_exploratory_gate':each and pooled,'deployment_approved':False})
pd.DataFrame(gate).to_csv(out/'LGA_Baseline_Promotion_Gate.csv',index=False)
# EDA of predictor/target distribution; positive source pairs retained, zero is not missing.
eda=df.groupby('to_year').agg(rows=('boundary_id','size'),lag_zero=('previous_mean',lambda q:(q==0).sum()),target_zero=('current_mean',lambda q:(q==0).sum()),lag_median=('previous_mean','median'),target_median=('current_mean','median'),target_max=('current_mean','max'),delta_log_mean=('delta_log1p','mean'),delta_log_std=('delta_log1p','std')).reset_index()
eda.to_csv(out/'LGA_ML_EDA_Annual.csv',index=False)
df[['boundary_id','boundary_name','from_year','to_year','from_collection','lag_log_ntl','log_pixel_count','bbox_mid_lon','bbox_mid_lat','spatial_band','target_log_ntl']].to_csv(out/'LGA_ML_Candidate_Features.csv',index=False)
# 2024 results chart
q=m[(m.design=='temporal')&(m.fold=='test_2024')].sort_values('rmse_log')
fig,ax=plt.subplots(figsize=(11,5.4),facecolor='#f5faf8');ax.set_facecolor('#f5faf8')
labels=[r.model+(' / geometry' if r.features=='history_geo' else ' / history') if r.model!='Persistence' else 'Persistence' for r in q.itertuples()]
bars=ax.barh(labels,q.rmse_log,color=['#087b69' if r=='Persistence' else '#84b2b2' for r in q.model]);ax.invert_yaxis();ax.bar_label(bars,fmt='%.5f',padding=4,fontsize=10);ax.set_xlim(0,q.rmse_log.max()*1.17);ax.set_xlabel('RMSE in log(1 + mean radiance), lower is better');ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);ax.set_title('NIEIP | 2024 chronological holdout (774 LGAs)',loc='left',fontweight='bold',fontsize=16);fig.tight_layout();fig.savefig(out/'NIEIP_LGA_2024_Holdout_RMSE.png',dpi=160);plt.close(fig)
audit={'observations':len(p),'within_version_pairs':len(df),'excluded_transition_pairs':774,'features':sets,'target':'next-year log1p mean radiance','folds':len(folds),'fit_count':len(folds)*len(models)*len(sets),'prediction_rows':len(pr),'promotion_pass_count':sum(x['passes_exploratory_gate'] for x in gate),'deployment_approved':False,'source_sha256':{p.name:sha(p) for p in (src,geo,orig)},'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},'limits':'Candidate inputs; fixed geometry; no ICT, GDP, population or causal conclusions. Train/test split by target year; geometry bands are not administrative boundaries. No future forecast after 2024.'}
(ev/'LGA_ML_Execution_Audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
