import pandas as pd,numpy as np
from stage1_charge import normalize_well_name,parse_dms_coordinate,load_formation_thickness_table,assign_stratigraphic_units,integrate_well_spi
b=pd.read_excel('bloco_map_v3.xlsx',sheet_name='Planilha2'); b['Norm_Poco']=[normalize_well_name(p) for p in b['Poço']];b['LATITUDE']=[parse_dms_coordinate(c) for c in b['Coordenadas LATITUDE']];b['LONGITUDE']=[parse_dms_coordinate(c) for c in b['Coordenadas LONGITUDE']];rx=pd.to_numeric(b['X'],errors='coerce');ry=pd.to_numeric(b['Y'],errors='coerce');sw=(rx>1000000).fillna(False);b['X']=np.where(sw,ry,rx);b['Y']=np.where(sw,rx,ry)
raw=[]
for fn in ['GQ_I.xlsx','GQ_II.xlsx','GQ_III.xlsx','GQ_IV.xlsx']:
 d=pd.read_excel(fn,sheet_name='Análise Geoquímica',skiprows=4);d['Poço']=d['Nome Poço ANP'];d['Norm_Poco']=[normalize_well_name(p) for p in d['Poço']]
 def col(prefix,default):return next((c for c in d.columns if str(c).startswith(prefix)),default)
 for key,cs in [('S1',col('S1','S1-Hidrocarbonetos livres (mg HC/g rocha)')),('S2',col('S2','S2-Hidrocarbonetos liberados (mg HC/g rocha)')),('Tmax',next((c for c in d.columns if 'temperatura' in str(c).lower()),'Temperatura máxima (oC)')),('Topo',next((c for c in d.columns if 'topo' in str(c).lower() and 'amostra' in str(c).lower()),'Topo Amostra registrada (metros)')),('Base',next((c for c in d.columns if 'base' in str(c).lower() and 'amostra' in str(c).lower()),'Base Amostra registrada (metros)'))]:d[key]=pd.to_numeric(d.get(cs,np.nan),errors='coerce')
 d['base_missing_raw']=d['Base'].isna();d['Base']=d['Base'].fillna(d['Topo']+10);d['src_name']=fn;raw.append(d)
a=pd.concat(raw,ignore_index=True);lookup=b.drop_duplicates(subset=['Norm_Poco']).set_index('Norm_Poco')[["X","Y","Coordenadas LATITUDE","Coordenadas LONGITUDE","LATITUDE","LONGITUDE","Topo (m)","Base(m)"]];g=a.join(lookup,on='Norm_Poco',rsuffix='_bloco');g['Poco']=g['Norm_Poco'];g['X']=pd.to_numeric(g['X'],errors='coerce');g['Y']=pd.to_numeric(g['Y'],errors='coerce');g['Topo_Formacao']=g['Topo (m)'];g['Base_Formacao']=g['Base(m)'];g=g.dropna(subset=['X','Y'])
b['Poco']=b['Norm_Poco'];
for key,col in [('S1','S1-Hidrocarbonetos livres (mg HC/g rocha)'),('S2','S2-Hidrocarbonetos liberados (mg HC/g rocha)'),('Tmax','Temperatura máxima (oC)'),('Topo','Topo Amostra registrada (metros)'),('Base','Base Amostra registrada (metros)')]:b[key]=pd.to_numeric(b.get(col,np.nan),errors='coerce')
b['base_missing_raw']=b['Base'].isna();b['Base']=b['Base'].fillna(b['Topo']+10);b['src_name']='bloco'
full=pd.concat([g,b.dropna(subset=['X','Y'])],ignore_index=True)
tables={}
for name,path,key in [('Coqueiro Seco','Fm_Coqueiro.xls','coqueiro'),('Muribeca','Fm_Muribeca.xls','muri')]:
 ft=load_formation_thickness_table(path)
 if 'Topo_m' not in ft.columns or 'Base_m' not in ft.columns:
  sub=b[b['Formação Geologica'].fillna('').str.lower().str.contains(key)].dropna(subset=['LATITUDE','LONGITUDE','Topo (m)','Base(m)'])
  if not sub.empty:ft=pd.DataFrame({'LATITUDE':sub['LATITUDE'],'LONGITUDE':sub['LONGITUDE'],'Topo_m':pd.to_numeric(sub['Topo (m)'],errors='coerce'),'Base_m':pd.to_numeric(sub['Base(m)'],errors='coerce'),'ESPESSURA':pd.to_numeric(sub['Espessura (m)'],errors='coerce').fillna(100)})
 tables[name]=ft
 print('TABLE',name,'rows',len(ft),'columns',list(ft.columns))
assigned=assign_stratigraphic_units(full,tables)
print('GQ initial rows',len(a),'GQ georef',len(g),'Bloco rows',len(b),'Bloco georef',len(b.dropna(subset=['X','Y'])),'Full rows',len(full),'Full unique wells',full['Poco'].nunique(),'Ro column exists?', 'Ro' in full.columns)
print('ASSIGN',assigned.Source_Unit.value_counts().to_dict())
for form in ['Coqueiro Seco','Muribeca']:
 f=assigned[assigned.Source_Unit==form]; res=integrate_well_spi(assigned,formation=form)
 print('FORM',form,'samples',len(f),'wells',len(res),'source',f.src_name.value_counts().to_dict(),'base originally missing',int(f.base_missing_raw.sum()),'zero dz',int((f.Base==f.Topo).sum()),'missing S1',int(f.S1.isna().sum()),'missing S2',int(f.S2.isna().sum()),'missing Tmax',int(f.Tmax.isna().sum()),'Q min/max/median',res.Q_exp.min(),res.Q_exp.max(),res.Q_exp.median())
matched=assigned[assigned.Source_Unit.isin(['Coqueiro Seco','Muribeca'])]; cols=['Poco','Topo','Base','S1','S2']; d=matched.duplicated(subset=cols,keep=False); print('duplicates candidates on well top base S1 S2',int(d.sum()))
print('BLoco unique wells',b.Norm_Poco.nunique()); print('MURI member value',[(str(k),int(v)) for k,v in assigned[assigned.Source_Unit=='Muribeca']['Membro Geologico'].value_counts(dropna=False).head(10).items()])
sel=matched; print('base missing fraction',int(sel.base_missing_raw.sum()),'/',len(sel)); common=['Poco','Topo','Base','S1','S2']; valid=sel.dropna(subset=common)
by=valid.groupby(common,dropna=False).agg(n=('src_name','size'),n_src=('src_name','nunique'));print('valid rows',len(valid),'candidate duplicate valid',int(by[by.n>1]['n'].sum()),'groups',len(by[by.n>1]),'cross-source groups',len(by[by.n_src>1]),'cross-source rows',int(by[by.n_src>1]['n'].sum()))
c=integrate_well_spi(assigned,'Coqueiro Seco');m=integrate_well_spi(assigned,'Muribeca');merged=pd.concat([c,m]).groupby('Poco').agg(X=('X','first'),Y=('Y','first'),Q_exp=('Q_exp','sum'));print('combined wells',len(merged),'common',len(set(c.Poco)&set(m.Poco)))
