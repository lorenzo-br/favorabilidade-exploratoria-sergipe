"""Approximate independent reproduction of regional isopach and basement grids.

An AIG float reader and explicit bilinear interpolation replace GDAL's warp;
point-wise differences against the project's previously exported A1 samples
are recorded. Do not call this identical to the production geospatial stack.
"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from read_aig import read_aig,reproject_points
from geodesia import utm24s
BASE=Path(__file__).resolve().parent;OUT=BASE/'derived'
raw,meta=read_aig(BASE/'raw/emba_sismic')
iso=pd.read_csv(BASE/'raw/HSEAL_ISOPACA.txt',sep=r'\s+',header=None,names=['Lon','Lat','Time_ms'],decimal=',')
for c in iso.columns:
    if iso[c].dtype=='object':iso[c]=iso[c].astype(str).str.replace(',','.').astype(float)
x,y=utm24s(iso.Lon,iso.Lat);tree=cKDTree(np.c_[x,y]);ival=iso.Time_ms.to_numpy()*1.25
nx,ny=1096,1407;gx=672500+(np.arange(nx)+.5)*250;gy=9031250-(np.arange(ny)+.5)*250
xx,yy=np.meshgrid(gx,gy);points=np.c_[xx.ravel(),yy.ravel()];del xx,yy
basement=np.empty(len(points));isopach=np.empty(len(points));step=30000
for i in range(0,len(points),step):
    p=points[i:i+step];basement[i:i+step]=np.abs(reproject_points(raw,meta,p[:,0],p[:,1]));_,j=tree.query(p);isopach[i:i+step]=ival[j]
    if i%(step*10)==0:print('structural',i,'/',len(points),flush=True)
basement=basement.reshape(ny,nx);isopach=isopach.reshape(ny,nx)
valid=np.isfinite(basement);before=int(valid.sum())
if not valid.any():raise ValueError('Empty reprojected basement')
idx=distance_transform_edt(~valid,return_distances=False,return_indices=True)
filled=basement[tuple(idx)]
w=pd.read_csv(BASE/'raw/fault_well_metrics.csv');w=w[w.population.isin(['barren_dry','discoveries'])]
px=np.clip(((w.x_utm.to_numpy()-672500)/250).astype(int),0,1095);py=np.clip(((9031250-w.y_utm.to_numpy())/250).astype(int),0,1406)
ref=w.basement_depth_point_m.to_numpy();diff=np.abs(filled[py,px]-ref)
report={'source_bounds':list(meta['bounds']),'source_shape':list(meta['shape']),'source_pixel_size':list(meta['pixel_size']),
        'source_finite_pixels':int(np.isfinite(raw).sum()),'grid_valid_pre_fill':before,
        'grid_filled_pixels':int((~valid).sum()),'comparison_n':len(w),
        'difference_to_a1_basement_samples_m':{'median':float(np.median(diff)),'mean':float(np.mean(diff)),
          'p90':float(np.quantile(diff,.9)),'max':float(np.max(diff))},
        'caution':'Independent AIG reading, coordinate transformation and bilinear interpolation; not a GDAL warp.'}
np.savez_compressed(OUT/'camadas_estruturais_independentes.npz',isopach=isopach,basement=filled,basement_valid=valid)
(OUT/'camadas_estruturais_metadados.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print('DONE',json.dumps(report,ensure_ascii=False),flush=True)
