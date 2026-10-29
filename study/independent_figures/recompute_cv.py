"""Independent fold-local GPR/Dijkstra/Random Forest feasibility experiment.

Uses centre-burned fault and independently reprojected basement rasters;
therefore the results are NOT a bit-for-bit rerun of the production stack.
The original repository's sparse graph and Dijkstra implementations are used.
"""
import os, sys, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from geodesia import utm24s
from read_raster import read_geotiff
from recompute_dijkstra import impl, source_selection
ROOT=Path(__file__).resolve().parents[1];BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'drive_src'))
from gpr_charge import AnisotropicChargeGPR
from stage1_charge import normalize_well_name

w=pd.read_csv(BASE/'raw/fault_well_metrics.csv');w=w[w.population.isin(['barren_dry','discoveries'])].copy()
w['key']=w.well_id.map(normalize_well_name)
w['cellx']=np.floor(w.x_utm/1000).astype(int);w['celly']=np.floor(w.y_utm/1000).astype(int)
w=w.sort_values(['cellx','celly']).reset_index(drop=True)
w['bx']=np.floor(w.x_utm/15000).astype(int);w['by']=np.floor(w.y_utm/15000).astype(int);w['fold']=(w.bx+w.by)%5
assert len(w)==246 and int((w.Target==1).sum())==39
labels_hist=json.loads((ROOT/'verify_oct27/new/pipeline_metrics.json').read_text())['benchmarks']['Proposed_RF']['y_true']
assert np.array_equal(pd.concat([w[w.fold==i] for i in range(5)]).Target.to_numpy(),np.asarray(labels_hist))
px=np.clip(((w.x_utm.to_numpy()-672500)/250).astype(int),0,1095)
py=np.clip(((9031250-w.y_utm.to_numpy())/250).astype(int),0,1406)
flat_index=py*1096+px
pxc=672500+(px+.5)*250;pyc=9031250-(py+.5)*250
layers=np.load(BASE/'derived/camadas_estruturais_independentes.npz')
base=layers['basement'][py,px];iso_values=layers['isopach'][py,px]
if not np.isfinite(base).all():raise ValueError('Basement sampling incomplete')
dj=np.load(BASE/'derived/dijkstra_independente.npz');fault=dj['fault'];cost=dj['cost'];full_access=dj['access']
dist=distance_transform_edt(~fault)*250.
density=gaussian_filter(fault.astype(float),sigma=8.)
static=np.column_stack((dist[py,px],density[py,px],iso_values,base))
assert np.isfinite(static).all()
def weights(coords):
    z=coords[:,None,:]-coords[None,:,:]
    d=np.mean(np.exp(-.5*np.sum(z*z,axis=-1)/(8000**2))/(2*np.pi*8000**2),axis=1)
    p=1/(d+.05*d.max());return p*(len(coords)/p.sum())

print('Building shared cost graph',flush=True)
adj=impl.build_cost_adjacency_matrix(cost,res_m=250.)
gx=672500+(np.arange(1096)+.5)*250;gy=9031250-(np.arange(1407)+.5)*250
xx,yy=np.meshgrid(gx,gy);gridcoords=np.c_[xx.ravel(),yy.ravel()];del xx,yy
pred=np.full(len(w),np.nan);trace=[]
for fold in range(5):
    tr=(w.fold.to_numpy()!=fold);te=~tr;testids=set(w.loc[te,'key']);charge=np.zeros(len(gridcoords),dtype=float);kernels={}
    for form in ['coqueiro','muribeca']:
        c=pd.read_csv(BASE/'derived'/f'fold_{fold}_{form}_controles.csv')
        if len(c)<3:raise ValueError(f'fold {fold}: only {len(c)} {form} controls')
        assert not c.Poco.isin(testids).any()
        gpr=AnisotropicChargeGPR().fit(c[['X','Y']].to_numpy(),c.Q_exp.to_numpy());kernels[form]=str(gpr.model.kernel_)
        for start in range(0,len(gridcoords),30000):
            charge[start:start+30000]+=gpr.predict(gridcoords[start:start+30000],return_std=False)
        print('fold',fold,'fitted',form,'n',len(c),'kernel',kernels[form],flush=True)
    charge=charge.reshape(1407,1096)
    active,picked,stride,scale=source_selection(charge)
    feature=np.zeros(len(w),dtype=float)
    for i,(r,c) in enumerate(picked):
        ds=impl.compute_dijkstra_shortest_distance(cost,[int(r*1096+c)],res_m=250.,adj_csr=adj)[0]
        feature+=charge[r,c]*scale*np.exp(-ds[flat_index]/15000.)
        if i%5==0:print('fold',fold,'dijkstra',i+1,'/',len(picked),flush=True)
    X=np.column_stack((feature,static));clf=RandomForestClassifier(n_estimators=150,max_depth=6,random_state=42)
    clf.fit(X[tr],w.Target.to_numpy()[tr],sample_weight=weights(w.loc[tr,['x_utm','y_utm']].to_numpy()))
    pred[te]=clf.predict_proba(X[te])[:,1]
    rec={'fold':fold,'n_train':int(tr.sum()),'n_test':int(te.sum()),'positive_test':int(w.loc[te,'Target'].sum()),
         'controls':{form:int(len(pd.read_csv(BASE/'derived'/f'fold_{fold}_{form}_controles.csv'))) for form in ['coqueiro','muribeca']},
         'kernels':kernels,'active_sources':int(len(active)),'selected_sources':int(len(picked)),
         'source_stride':int(stride),'weight_scale':float(scale)}
    trace.append(rec);print('FOLD_DONE',json.dumps(rec,ensure_ascii=False),flush=True)
if not np.isfinite(pred).all():raise ValueError('OOF predictions incomplete')
w['escore_oof_experimento_independente']=pred
w[['well_id','x_utm','y_utm','Target','fold','escore_oof_experimento_independente']].to_csv(BASE/'dados_derivados/predicoes_oof_experimento.csv',index=False)
y=w.Target.to_numpy();auc=roc_auc_score(y,pred);ap=average_precision_score(y,pred)
# Feasibility cross-check: compare a full-data model at wells with the stored
# historical raster. This detects differences, but matching is not assumed.
Xall=np.column_stack((full_access[py,px],static));rf=RandomForestClassifier(n_estimators=150,max_depth=6,random_state=42)
rf.fit(Xall,y,sample_weight=weights(w[['x_utm','y_utm']].to_numpy()))
full_at_wells=rf.predict_proba(Xall)[:,1];historic,bounds=read_geotiff(ROOT/'verify_oct27/new/favorability_map.tif');old=historic[py,px]
comparison={'n':len(w),'mae':float(np.mean(np.abs(full_at_wells-old))),
    'median_abs_difference':float(np.median(np.abs(full_at_wells-old))),
    'pearson_correlation':float(np.corrcoef(full_at_wells,old)[0,1]),
    'exact_fraction':float(np.mean(np.isclose(full_at_wells,old,atol=1e-12,rtol=0)))}
metadata={'roc_auc':float(auc),'average_precision':float(ap),'prevalence':float(y.mean()),
          'n_wells':len(w),'positive':int(y.sum()),'folds':trace,'full_data_crosscheck_historical_raster_at_wells':comparison,
          'fold_imputers':json.loads((BASE/'dados_derivados/imputacao_rf_metadados.json').read_text())['fold_imputers'],
          'limitations':['Fault raster independently rasterized by pixel-centre rule, not verified pixel-wise against GDAL.',
                         'Basement independently reprojected from the AIG source; sampling differs from the A1 GDAL audit.',
                         'Formation-boundary and control records from test wells and test blocks were excluded.',
                         'Thickness imputer was fitted within each fold but used only 2 to 4 labeled wells.',
                         'Two conflicting geochemical well locations were excluded and Ro measurements were restored; the historical raster is not directly comparable.',
                         'Some geological/stratigraphic assumptions and identifier matches need expert validation.',
                         'This is an independent experimental evaluation, not proof of the historical map provenance.']}
(BASE/'dados_derivados/validacao_experimental_metadados.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
print('ALL_DONE',json.dumps(metadata,ensure_ascii=False),flush=True)
