"""Fit the independently reproduced final RF, score the grid and explain it.

SHAP-style interventional Shapley values are calculated exactly over all
coalitions of the five inputs and the 246 training wells as background.
They differ from the original no-background TreeExplainer configuration.
"""
from pathlib import Path
import io,json,math
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt,gaussian_filter
from sklearn.ensemble import RandomForestClassifier
from PIL import Image,TiffImagePlugin
from read_raster import read_geotiff
BASE=Path(__file__).resolve().parent;ROOT=BASE.parent
w=pd.read_csv(BASE/'raw/fault_well_metrics.csv');w=w[w.population.isin(['barren_dry','discoveries'])].copy()
w['cellx']=np.floor(w.x_utm/1000).astype(int);w['celly']=np.floor(w.y_utm/1000).astype(int)
w=w.sort_values(['cellx','celly']).reset_index(drop=True)
assert len(w)==246 and w.Target.sum()==39
px=np.clip(((w.x_utm.to_numpy()-672500)/250).astype(int),0,1095)
py=np.clip(((9031250-w.y_utm.to_numpy())/250).astype(int),0,1406)
d=np.load(BASE/'derived/dijkstra_independente.npz');layer=np.load(BASE/'derived/camadas_estruturais_independentes.npz');g=np.load(BASE/'derived/gpr_duas_formacoes.npz')
fault=d['fault'];access=d['access'];dist=distance_transform_edt(~fault)*250.;density=gaussian_filter(fault.astype(float),sigma=8.)
isopach=layer['isopach'];basement=layer['basement'];arrs=[access,dist,density,isopach,basement]
X=np.column_stack([a[py,px] for a in arrs]);y=w.Target.to_numpy();coords=w[['x_utm','y_utm']].to_numpy()
delta=coords[:,None,:]-coords[None,:,:];rho=np.mean(np.exp(-.5*np.sum(delta*delta,axis=-1)/(8000.**2))/(2*np.pi*8000.**2),axis=1)
weights=1/(rho+.05*rho.max());weights*=len(coords)/weights.sum()
rf=RandomForestClassifier(n_estimators=150,max_depth=6,random_state=42).fit(X,y,sample_weight=weights)
gridscore=np.empty(access.size,dtype=np.float32);step=30000
for i in range(0,len(gridscore),step):
    features=np.column_stack([a.ravel()[i:i+step] for a in arrs]);gridscore[i:i+step]=rf.predict_proba(features)[:,1]
    if i%(step*10)==0:print('RF grid',i,'/',len(gridscore),flush=True)
gridscore=gridscore.reshape(access.shape)
coq=pd.read_csv(BASE/'derived/controles_coqueiro.csv');mur=pd.read_csv(BASE/'derived/controles_muribeca.csv')
ctrl=pd.concat([coq,mur]).drop_duplicates('Poco')[['X','Y']].to_numpy();assert len(ctrl)>0
gmeta=json.loads((BASE/'derived/gpr_metadados.json').read_text());prior=gmeta['coqueiro']['prior_variance']+gmeta['muribeca']['prior_variance']
total_var=(g['coqueiro_variancia']+g['muribeca_variancia']).ravel()
ny,nx=access.shape; support=np.empty(access.size,dtype=np.float32)
for i in range(0,len(support),step):
    idx=np.arange(i,min(i+step,len(support)));rows=idx//nx;cols=idx%nx
    xy=np.column_stack((672500+(cols+.5)*250,9031250-(rows+.5)*250))
    delta=xy[:,None,:]-ctrl[None,:,:]
    rho=np.sum(np.exp(-.5*np.sum(delta*delta,axis=-1)/(10000.**2))/(2*np.pi*10000.**2),axis=1)
    support[i:i+step]=np.clip(1-total_var[i:i+step]/prior,0,1)*(1-np.exp(-rho/2.5e-9))
support=support.reshape(access.shape)

def save_geotiff(path,arr):
    f=arr.astype(np.float32)
    tags=TiffImagePlugin.ImageFileDirectory_v2()
    tags[33550]=(250.,250.,0.);tags.tagtype[33550]=12
    tags[33922]=(0.,0.,0.,672500.,9031250.,0.);tags.tagtype[33922]=12
    tags[34735]=(1,1,0,7,1024,0,1,1,1025,0,1,1,1026,34737,27,0,2049,34737,12,27,2054,0,1,9102,3072,0,1,31984,3076,0,1,9001);tags.tagtype[34735]=3
    tags[34737]='SIRGAS 2000 / UTM zone 24S|SIRGAS 2000|';tags.tagtype[34737]=2
    dest=BASE/'dados_derivados'/path
    Image.fromarray(f,mode='F').save(dest,format='TIFF',compression='raw',tiffinfo=tags)
    with Image.open(dest) as im:
        assert im.size==(nx,ny) and 31984 in im.tag_v2[34735] and np.array_equal(np.asarray(im),f)
save_geotiff('favorabilidade_independente.tif',gridscore)
save_geotiff('suporte_independente.tif',support)
historic,_=read_geotiff(ROOT/'verify_oct27/new/favorability_map.tif')
diff=np.abs(gridscore-historic)
report={'wells':len(w),'score_min':float(gridscore.min()),'score_max':float(gridscore.max()),
        'score_mean':float(gridscore.mean()),'support_max':float(support.max()),
        'score_difference_historical_grid':{'mean_abs':float(diff.mean()),'median_abs':float(np.median(diff)),
           'pearson_correlation':float(np.corrcoef(gridscore.ravel(),historic.ravel())[0,1]),
           'mae_at_wells':float(np.mean(diff[py,px]))},
        'n_geochemical_control_wells':len(ctrl),'rf_n_estimators':150,'rf_max_depth':6,
        'shap_method':'Exact Shapley coalition enumeration with empirical interventional background of all 246 model-training wells'}
(BASE/'dados_derivados/mapa_independente_metadados.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
pd.DataFrame(X,columns=['Charge_Access','Dist_Fault','Fault_Density','Isopach','Basement_Depth']).assign(well_id=w.well_id.to_numpy(),Target=y).to_csv(BASE/'dados_derivados/atributos_pocos_modelo_independente.csv',index=False)
print('GRID_REPORT',json.dumps(report,ensure_ascii=False),flush=True)

# Five features imply only 2^5 = 32 coalitions. Each missing-feature value
# is integrated over the empirical background of all 246 training wells.
n,m=X.shape; coalition=np.empty((1<<m,n));background=X.copy()
for mask in range(1<<m):
    hybrid=np.tile(background,(n,1))
    for j in range(m):
        if mask & (1<<j):hybrid[:,j]=np.repeat(X[:,j],n)
    coalition[mask]=rf.predict_proba(hybrid)[:,1].reshape(n,n).mean(axis=1)
    if mask%4==0:print('Shapley coalition',mask,'/',1<<m,flush=True)
phi=np.zeros((n,m))
for j in range(m):
    for mask in range(1<<m):
        if mask & (1<<j):continue
        nset=mask.bit_count();weight=math.factorial(nset)*math.factorial(m-nset-1)/math.factorial(m)
        phi[:,j]+=weight*(coalition[mask|(1<<j)]-coalition[mask])
baseline=coalition[0];pred=rf.predict_proba(X)[:,1]
error=float(np.max(np.abs(baseline+phi.sum(axis=1)-pred)))
if error>1e-10:raise ValueError(f'Shapley efficiency check failed: {error}')
shap=pd.DataFrame(phi,columns=['Charge_Access','Dist_Fault','Fault_Density','Isopach','Basement_Depth'])
shap.insert(0,'well_id',w.well_id.to_numpy());shap['base_value']=baseline;shap['prediction']=pred
shap.to_csv(BASE/'dados_derivados/shapley_pocos_modelo_independente.csv',index=False)
shrep={'background_n':n,'n_coalitions':1<<m,'max_additivity_error':error,
       'mean_absolute_shapley':{col:float(np.mean(np.abs(shap[col]))) for col in ['Charge_Access','Dist_Fault','Fault_Density','Isopach','Basement_Depth']},
       'caution':'Interventional empirical-background Shapley values; inputs may be correlated, not causal effects.'}
(BASE/'dados_derivados/shapley_metadados.json').write_text(json.dumps(shrep,indent=2,ensure_ascii=False),encoding='utf-8')
print('SHAP_REPORT',json.dumps(shrep,ensure_ascii=False),flush=True)
