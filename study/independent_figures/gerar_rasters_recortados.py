"""Write two copies of the raster with nodata outside the provisional ROI."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image,TiffImagePlugin
import recorte

HERE=Path(__file__).resolve().parent
D=HERE/'dados_derivados';roi=recorte.grid_mask()
result={}
for stem in ['favorabilidade_independente','suporte_independente']:
    src=D/(stem+'.tif');dest=D/(stem+'_recorte_provisorio.tif')
    with Image.open(src) as im:
        original=np.asarray(im,dtype=np.float32); geotags={k:im.tag_v2[k] for k in (33550,33922,34735,34737)}
    a=np.where(roi,original,np.float32(-9999)).astype(np.float32)
    tags=TiffImagePlugin.ImageFileDirectory_v2()
    for k,v in geotags.items():tags[k]=v;tags.tagtype[k]=12 if k in (33550,33922) else (3 if k==34735 else 2)
    tags[42113]='-9999';tags.tagtype[42113]=2
    Image.fromarray(a,mode='F').save(dest,format='TIFF',compression='raw',tiffinfo=tags)
    with Image.open(dest) as im:
        b=np.asarray(im);assert np.array_equal(b,a) and im.tag_v2[42113]=='-9999' and 31984 in im.tag_v2[34735]
        assert np.array_equal(b[roi],original[roi]) and np.all(b[~roi]==-9999)
    result[dest.name]={'pixels_validos':int(roi.sum()),'pixels_nodata':int((~roi).sum()),'nodata':-9999,'epsg':31984}
w=pd.read_csv(HERE/'raw/fault_well_metrics.csv');w=w[w.population.isin(['barren_dry','discoveries'])]
inside=recorte.contains(w.x_utm,w.y_utm);outside=w.loc[~inside,['well_id','population','x_utm','y_utm']]
result['mascara']={'fonte':recorte.LABEL,'area_grade_km2':float(roi.sum()*.25*.25),'n_pocos_dentro':int(inside.sum()),'pocos_fora':outside.to_dict('records')}
(D/'verificacao_recorte.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
