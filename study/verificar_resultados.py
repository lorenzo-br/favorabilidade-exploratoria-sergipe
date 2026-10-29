"""Conferência numérica e estrutural da execução experimental."""
from pathlib import Path
import sys,json,hashlib,xml.etree.ElementTree as ET
import numpy as np,pandas as pd
from PIL import Image
from pypdf import PdfReader
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score,average_precision_score

R=Path(__file__).resolve().parent;B=R/'independent_figures';D=B/'dados_derivados';sys.path.insert(0,str(B));sys.path.insert(0,str(R/'drive_src'))
import recorte
from stage1_charge import normalize_well_name
names=['fig01_pocos_e_dominio','fig02_fluxo_pipeline_independente','fig03_custos_dijkstra_reproducao',
 'fig04_acessibilidade_e_fontes_reproducao','fig05_densidade_e_pesos','fig06_blocos_e_folds_reconstruidos',
 'fig07_roc_precision_recall_independente','fig08_ordenacao_acumulada_independente','fig09_shapley_independente',
 'fig10_escore_e_suporte_independentes','figS1_gpr_formacoes_reproducao','figS2_dependencias_shapley_independentes',
 'figS3_suporte_independente','figS4_quadrantes_independentes','figS5_validacao_espessura_rf','figS6_cobertura_imputacao_rf']
hashes={}
for name in names:
    for ext in ['png','pdf','svg']:
        p=B/'figuras'/f'{name}.{ext}';assert p.is_file() and p.stat().st_size>1000
        if ext=='png':
            with Image.open(p) as im:im.verify();assert im.info.get('dpi') and abs(im.info['dpi'][0]-300)<1
        if ext=='pdf':assert len(PdfReader(str(p)).pages)==1
        if ext=='svg':ET.parse(p)
        hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()

roi=recorte.grid_mask();assert int(roi.sum())==371206
for n in ['favorabilidade_independente','suporte_independente']:
    with Image.open(D/(n+'.tif')) as im:source=np.asarray(im).copy();assert source.shape==roi.shape and np.isfinite(source).all()
    with Image.open(D/(n+'_recorte_provisorio.tif')) as im:
        masked=np.asarray(im).copy();assert im.tag_v2[42113]=='-9999' and 31984 in im.tag_v2[34735]
    assert np.array_equal(source[roi],masked[roi]) and (masked[~roi]==-9999).all()

with np.load(B/'derived/gpr_duas_formacoes.npz') as g:
    assert len(g.files)==4 and all(g[k].shape==roi.shape and np.isfinite(g[k]).all() for k in g.files)
with np.load(B/'derived/dijkstra_independente.npz') as dj:
    assert dj['access'].shape==roi.shape and np.isfinite(dj['access']).all() and len(dj['sources'])==25
meta=json.loads((D/'imputacao_rf_metadados.json').read_text());df=pd.read_csv(D/'intervalos_apos_imputacao_rf.csv')
train=pd.read_csv(D/'intervalos_medidos_treino_rf.csv');features=['Topo','X','Y']
assert len(train)==9 and train.Poco.nunique()==4 and not train.duplicated(['Poco','Topo','Base']).any()
rf=RandomForestRegressor(n_estimators=300,min_samples_leaf=2,random_state=42,n_jobs=-1).fit(train[features],train.espessura_medida)
dfi=df[df.base_imputada_rf];expected=rf.predict(dfi[features]);actual=(dfi.Base-dfi.Topo).to_numpy()
assert np.allclose(expected,actual,atol=1e-9,rtol=0) and (actual>0).all()
eligible=df.Source_Unit.isin(['Coqueiro Seco','Muribeca']);assert int(eligible.sum())==meta['eligible_rows']
assert int((eligible&df.base_imputada_rf).sum())==meta['imputed_eligible_rows']
assert not df.Poco.isin(meta['coordinate_discrepancy_excluded_wells']).any()
cross=pd.read_csv(D/'predicoes_oof_experimento.csv',float_precision='round_trip');m=json.loads((D/'validacao_experimental_metadados.json').read_text())
assert len(cross)==246 and cross.Target.sum()==39
y=cross.Target.to_numpy();p=cross.escore_oof_experimento_independente.to_numpy()
assert abs(roc_auc_score(y,p)-m['roc_auc'])<1e-12 and abs(average_precision_score(y,p)-m['average_precision'])<1e-12
for fold in range(5):
    testids=set(cross[cross.fold==fold].well_id.map(normalize_well_name))
    imeta=meta['fold_imputers'][fold];assert not testids.intersection(imeta['label_wells'])
    for form in ['coqueiro','muribeca']:
        c=pd.read_csv(B/'derived'/f'fold_{fold}_{form}_controles.csv');assert not c.Poco.isin(testids).any()
sh=pd.read_csv(D/'shapley_pocos_modelo_independente.csv');cols=['Charge_Access','Dist_Fault','Fault_Density','Isopach','Basement_Depth']
err=np.max(np.abs(sh.base_value+sh[cols].sum(axis=1)-sh.prediction));assert err<1e-10
cats=pd.read_csv(D/'quadrantes_grade_independente.csv');assert int(cats.celulas.sum())==int(roi.sum()) and abs(cats.percentual.sum()-100)<1e-9
result={'figuras':len(names),'arquivos_figuras':len(hashes),'dpi':300,'roi_celulas':int(roi.sum()),
 'controle_previsoes_de_espessura':'2411 registros elegíveis reproduzidos pelo regressor','roc_auc':m['roc_auc'],
 'average_precision':m['average_precision'],'shapley_max_erro_aditividade':float(err),'sha256_figuras':hashes}
(R/'verificacao_final.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('VALIDACAO',json.dumps({k:v for k,v in result.items() if k!='sha256_figuras'},ensure_ascii=False))
