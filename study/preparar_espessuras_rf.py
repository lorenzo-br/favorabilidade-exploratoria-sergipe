"""Cenário experimental RF para espessura; dados anteriores são somente leitura.

Treina o imputador somente nas amostras medidas dos poços de treinamento em
cada fold espacial. Predição usa Topo/X/Y e NÃO usa formação derivada de 10 m.
As tabelas de formação também são construídas a partir do treino de cada fold.
"""
from pathlib import Path
import os,sys,runpy,json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parent;SRC=ROOT/'drive_src';B=ROOT/'independent_figures';D=B/'derived';OUT=B/'dados_derivados'
D.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True);sys.path.insert(0,str(SRC));sys.path.insert(0,str(B));os.chdir(SRC)
d=runpy.run_path(str(SRC/'audit_geo.py'))
from stage1_charge import normalize_well_name,assign_stratigraphic_units,integrate_well_spi
from geodesia import utm24s
full=d['full'].copy();bloco=d['b'].copy()
# Restore the Ro column expected by integrate_well_spi. The independent
# predecessor loaded 'Ro (%) Media' but never mapped it to the standardized
# 'Ro' column, so real measurements could not affect maturity.
if 'Ro (%) Media' not in full.columns:raise ValueError('Coluna original de Ro ausente')
full['Ro']=pd.to_numeric(full['Ro (%) Media'],errors='coerce')
w_all=pd.read_csv(B/'raw/fault_well_metrics.csv');w_all['key']=w_all.well_id.map(normalize_well_name)
if w_all.key.duplicated().any():raise ValueError('IDs normalizados não são únicos no cadastro de poços')
w=w_all[w_all.population.isin(['barren_dry','discoveries'])].copy()
w['key']=w.well_id.map(normalize_well_name);w['bx']=np.floor(w.x_utm/15000).astype(int);w['by']=np.floor(w.y_utm/15000).astype(int);w['fold']=(w.bx+w.by)%5

# The two spreadsheets' X/Y fields include mixed UTM zones and other errors.
# Use their geographic coordinates as SIRGAS 2000, project to EPSG:31984,
# and exclude wells whose geographic position disagrees by >1 km with the
# independent, normalized ANP well catalog. This rule is a conservative
# diagnostic, not proof of a well's true coordinates.
well=bloco.drop_duplicates('Norm_Poco')[['Norm_Poco','Poco','X','Y','LATITUDE','LONGITUDE']].copy()
gx,gy=utm24s(well.LONGITUDE.to_numpy(),well.LATITUDE.to_numpy());well['x_geografico']=gx;well['y_geografico']=gy
well['dif_xy_geografico_m']=np.hypot(well.X-gx,well.Y-gy)
well=well.merge(w_all[['key','well_id','x_utm','y_utm']],left_on='Norm_Poco',right_on='key',how='left',validate='one_to_one')
well['dif_anp_geografico_m']=np.hypot(well.x_geografico-well.x_utm,well.y_geografico-well.y_utm)
exclude=set(well.loc[well.dif_anp_geografico_m>1000,'Poco'])
well['excluido_geoq_inconsistencia']=well.Poco.isin(exclude)
well.to_csv(OUT/'auditoria_coordenadas_geoquimica.csv',index=False)
if exclude!={'1TC1SE','1FVB1SE'}:raise ValueError(f'Conjunto inesperado de inconsistências: {exclude}')
def project_geographic(frame):
    f=frame.loc[~frame.Poco.isin(exclude)].copy();valid=f.LATITUDE.notna()&f.LONGITUDE.notna()
    f.loc[~valid,['X','Y']]=np.nan
    x,y=utm24s(f.loc[valid,'LONGITUDE'].to_numpy(),f.loc[valid,'LATITUDE'].to_numpy())
    f.loc[valid,'X']=x;f.loc[valid,'Y']=y
    return f
full=project_geographic(full);bloco=project_geographic(bloco)

def valid_block(frame,blocks,testids):
    xy=frame[['X','Y']].apply(pd.to_numeric,errors='coerce');valid=xy.notna().all(axis=1)
    keys=[(int(x//15000),int(y//15000)) if ok else None for x,y,ok in zip(xy.X,xy.Y,valid)]
    return np.array([k in blocks for k in keys]) & ~frame['Norm_Poco'].isin(testids).to_numpy()

def training_tables(frame):
    result={}
    for name,key in [('Coqueiro Seco','coqueiro'),('Muribeca','muri')]:
        f=frame[frame['Formação Geologica'].fillna('').str.lower().str.contains(key)].dropna(subset=['LATITUDE','LONGITUDE','Topo (m)','Base(m)'])
        result[name]=pd.DataFrame({'LATITUDE':f['LATITUDE'],'LONGITUDE':f['LONGITUDE'],
            'Topo_m':pd.to_numeric(f['Topo (m)'],errors='coerce'),'Base_m':pd.to_numeric(f['Base(m)'],errors='coerce'),
            'ESPESSURA':pd.to_numeric(f['Espessura (m)'],errors='coerce').fillna(100.)})
    return result

fulltables=training_tables(bloco)

def labels_from_measured(part,tables):
    # Values of missing Base are never used here; all targets are measured.
    subset=part.loc[(~part.base_missing_raw)&part.Topo.notna()&part.Base.notna()].copy()
    subset=subset.loc[((subset.Base-subset.Topo).abs()>0)&(subset.S1.notna()|subset.S2.notna())].copy()
    subset=assign_stratigraphic_units(subset,tables)
    subset=subset[subset.Source_Unit.isin(['Coqueiro Seco','Muribeca'])].copy()
    subset=subset.drop_duplicates(['Poco','Topo','Base'])
    subset['espessura_medida']=(subset.Base-subset.Topo).abs()
    assert subset[['Topo','X','Y','espessura_medida']].notna().all().all()
    return subset

FEATURES=['Topo','X','Y']
def fit_rf(obs):
    if len(obs)<2 or obs.Poco.nunique()<2:
        raise RuntimeError(f'Treino insuficiente no fold: {len(obs)} intervalos, {obs.Poco.nunique()} poços')
    return RandomForestRegressor(n_estimators=300,min_samples_leaf=2,random_state=42,n_jobs=-1).fit(obs[FEATURES],obs.espessura_medida)

def fill_and_assign(part,tables,model):
    result=part.copy()
    zero=(~result.base_missing_raw)&result.Topo.notna()&result.Base.notna()&((result.Base-result.Topo).abs()==0)
    candidate=(result.base_missing_raw|zero)&result.Topo.notna()&result[['X','Y']].notna().all(axis=1)
    # Remove fallback 10 m inherited from original audit. Rows without a
    # usable Topo or coordinates remain incomplete and are not imputed.
    result.loc[result.base_missing_raw,'Base']=np.nan
    pred=model.predict(result.loc[candidate,FEATURES]) if candidate.any() else np.array([])
    if not np.isfinite(pred).all() or not (pred>0).all():raise ValueError('Espessura prevista inválida')
    result.loc[candidate,'Base']=result.loc[candidate,'Topo']+pred
    result['base_imputada_rf']=candidate;result['base_zero_substituida']=zero
    measured=(~part.base_missing_raw)&~zero
    assert result.loc[measured,'Base'].equals(part.loc[measured,'Base'])
    result=assign_stratigraphic_units(result,tables)
    eligible=result.Source_Unit.isin(['Coqueiro Seco','Muribeca'])
    assert result.loc[eligible,'Base'].notna().all() and ((result.loc[eligible,'Base']-result.loc[eligible,'Topo']).abs()>0).all()
    return result

def control_outputs(assigned,prefix):
    summary={}
    for form,key in [('Coqueiro Seco','coqueiro'),('Muribeca','muribeca')]:
        c=integrate_well_spi(assigned,formation=form)
        c.to_csv(D/(prefix+key+'_controles.csv'),index=False)
        summary[key]={'n_wells':len(c),'rows':int((assigned.Source_Unit==form).sum()),
                      'rows_predicted':int(((assigned.Source_Unit==form)&assigned.base_imputada_rf).sum())}
    return summary

observed=labels_from_measured(full,fulltables);model=fit_rf(observed)
observed[['Poco','Topo','Base','X','Y','Source_Unit','espessura_medida']].to_csv(OUT/'intervalos_medidos_treino_rf.csv',index=False)
# Isolated, grouped assessment of this regressor on known values.
out=[]
for tr,te in LeaveOneGroupOut().split(observed,observed.espessura_medida,groups=observed.Poco):
    subset=observed.iloc[tr];held=observed.iloc[te];rf=fit_rf(subset)
    for (_,row),val in zip(held.iterrows(),rf.predict(held[FEATURES])):
        out.append({'poco':row.Poco,'topo_m':row.Topo,'formacao':row.Source_Unit,'observado_m':row.espessura_medida,
                    'estimado_rf_m':float(val),'constante_10m_m':10.0,'mediana_treino_m':float(subset.espessura_medida.median())})
oof=pd.DataFrame(out);oof.to_csv(OUT/'espessura_oof_por_poco.csv',index=False)
cv={k:{'mae_m':float(mean_absolute_error(oof.observado_m,oof[col])),
       'mae_medio_por_poco_m':float(pd.DataFrame({'poco':oof.poco,'erro':abs(oof[col]-oof.observado_m)}).groupby('poco').erro.mean().mean())}
    for k,col in [('rf','estimado_rf_m'),('10m','constante_10m_m'),('mediana','mediana_treino_m')]}
assigned=fill_and_assign(full,fulltables,model)
summary=control_outputs(assigned,'controles_')
for key in ['coqueiro','muribeca']:
    # standard filenames expected by the GPR
    os.replace(D/('controles_'+key+'_controles.csv'),D/('controles_'+key+'.csv'))
cols=['Poco','Topo','Base','X','Y','S1','S2','Tmax','Ro','src_name','Source_Unit','base_missing_raw','base_imputada_rf','base_zero_substituida']
assigned[cols].to_csv(OUT/'intervalos_apos_imputacao_rf.csv',index=False)
baseline=assign_stratigraphic_units(full,fulltables)
comparison=[]
for form in ['Coqueiro Seco','Muribeca']:
    old=integrate_well_spi(baseline,form)[['Poco','Q_exp']].rename(columns={'Q_exp':'qexp_10m'})
    new=integrate_well_spi(assigned,form)[['Poco','Q_exp']].rename(columns={'Q_exp':'qexp_rf'})
    joined=old.merge(new,on='Poco',how='outer');joined.insert(0,'formacao',form);comparison.append(joined)
pd.concat(comparison,ignore_index=True).to_csv(OUT/'qexp_rf_e_10m_coordenadas_corrigidas.csv',index=False)
eligible=assigned.Source_Unit.isin(['Coqueiro Seco','Muribeca']);imputed=eligible&assigned.base_imputada_rf
s2=assigned.S2.fillna(0).clip(lower=0);tmax=assigned.Tmax
ro_primary=eligible&assigned.Ro.notna()&(assigned.Ro>0)&((s2<.2)|tmax.isna()|(tmax<300))
vals=(assigned.loc[imputed,'Base']-assigned.loc[imputed,'Topo']).abs().to_numpy()
xy=assigned.loc[imputed,['X','Y']].to_numpy();ref=observed[['X','Y']].drop_duplicates().to_numpy()
dist=cKDTree(ref).query(xy)[0]/1000 if len(xy) else np.array([])
tops=assigned.loc[imputed,'Topo'].to_numpy();train_top=observed.Topo.to_numpy()
report={'mode':'experimental_por_solicitacao; nao validado para adocao final',
 'features':FEATURES,'n_estimators':300,'min_samples_leaf':2,'random_state':42,
 'measured_training_rows':len(observed),'measured_training_wells':int(observed.Poco.nunique()),
 'training_wells':sorted(observed.Poco.unique().tolist()),'training_counts_by_formation':observed.Source_Unit.value_counts().to_dict(),
 'eligible_rows_with_ro':int((eligible&assigned.Ro.notna()&(assigned.Ro>0)).sum()),
 'eligible_rows_ro_primary':int(ro_primary.sum()),
 'observed_min_m':float(observed.espessura_medida.min()),'observed_max_m':float(observed.espessura_medida.max()),
 'initial_eligible_missing_baseline':int(((baseline.Source_Unit.isin(['Coqueiro Seco','Muribeca']))&baseline.base_missing_raw).sum()),
 'all_imputed_rows':int(assigned.base_imputada_rf.sum()),'imputed_eligible_rows':int(imputed.sum()),'eligible_rows':int(eligible.sum()),
 'predicted_m':{'min':float(vals.min()),'median':float(np.median(vals)),'max':float(vals.max())},
 'nearest_measured_well_km':{'median':float(np.median(dist)),'p90':float(np.percentile(dist,90)),'max':float(dist.max())},
 'eligible_imputed_top_outside_observed_range':int(((tops<train_top.min())|(tops>train_top.max())).sum()),
 'eligible_imputed_top_outside_observed_fraction':float(np.mean((tops<train_top.min())|(tops>train_top.max()))),
 'controls':summary,'leave_one_well_out_regressor_only':cv,
 'coordinate_policy':'Projeção das coordenadas geográficas para SIRGAS 2000 UTM 24S; poços com diferença superior a 1 km em relação ao cadastro ANP excluídos da geoquímica e das referências estratigráficas, mas mantidos na classificação.',
 'coordinate_discrepancy_excluded_wells':sorted(exclude),
 'limitations':['Somente 9 valores únicos em 4 poços; ausência possivelmente não aleatória.',
 'Seleção das amostras observadas para o teste do regressor utiliza tabelas estratigráficas da base completa.',
 'As estimativas pontuais não representam incerteza de imputação; o modelo não contém atributo de formação.',
 'Treino do imputador e seleção estratigráfica da validação do classificador são feitos em cada fold.']}

folds=[]
for fold in range(5):
    train=w[w.fold!=fold];test=w[w.fold==fold];blocks=set(zip(train.bx,train.by));testids=set(test.key)
    part=full[valid_block(full,blocks,testids)].copy();b=bloco[valid_block(bloco,blocks,testids)].copy();tables=training_tables(b)
    lbl=labels_from_measured(part,tables);assert not lbl.Poco.isin(testids).any()
    rf=fit_rf(lbl);assigned_fold=fill_and_assign(part,tables,rf)
    cs=control_outputs(assigned_fold,f'fold_{fold}_')
    for key in ['coqueiro','muribeca']:
        c=pd.read_csv(D/f'fold_{fold}_{key}_controles.csv');assert not c.Poco.isin(testids).any()
    info={'fold':fold,'regressor_labels':len(lbl),'regressor_wells':int(lbl.Poco.nunique()),
          'label_wells':sorted(lbl.Poco.unique().tolist()),'label_counts_by_formation':lbl.Source_Unit.value_counts().to_dict(),
          'controls':cs}
    folds.append(info);print('FOLD_IMPUTER',json.dumps(info,ensure_ascii=False),flush=True)
report['fold_imputers']=folds
(OUT/'imputacao_rf_metadados.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('IMPUTATION_COMPLETE',json.dumps(report,ensure_ascii=False),flush=True)
