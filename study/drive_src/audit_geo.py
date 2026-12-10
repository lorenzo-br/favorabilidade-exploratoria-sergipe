import pandas as pd,numpy as np
from stage1_charge import normalize_well_name, parse_dms_coordinate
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
