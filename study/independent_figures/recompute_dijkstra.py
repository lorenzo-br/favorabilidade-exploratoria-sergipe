"""Independent 250 m polygon-centre burn and repository Dijkstra computation.

The original sparse-graph and shortest-path functions are imported unchanged.
No GDAL/rasterio is available, so polygon rasterization is independently
implemented and must not be represented as bit-for-bit identical to GDAL.
"""
import sys, types, json, os
from pathlib import Path
import numpy as np
from matplotlib.path import Path as MplPath
from scipy.ndimage import distance_transform_edt
from geodesia import read_polygon_shp

BASE=Path(__file__).resolve().parent
OUT=BASE/'derived'; OUT.mkdir(exist_ok=True)
ROOT=BASE.parent
stub=types.ModuleType('geopandas');stub.GeoDataFrame=object
sys.modules['geopandas']=stub
sys.path.insert(0,str(ROOT/'drive_src'))
import migration as impl

def rasterize_centres(records,h,w,minx,maxy,res):
    burn=np.zeros((h,w),dtype=bool)
    for n,rings in enumerate(records):
        valid=[p for p in rings if len(p)>=3]
        if not valid: continue
        p=np.concatenate(valid)
        c0=max(0,int(np.floor((p[:,0].min()-minx)/res)))
        c1=min(w,int(np.floor((p[:,0].max()-minx)/res))+1)
        r0=max(0,int(np.floor((maxy-p[:,1].max())/res)))
        r1=min(h,int(np.floor((maxy-p[:,1].min())/res))+1)
        if c1<=c0 or r1<=r0:continue
        xs=minx+(np.arange(c0,c1)+.5)*res
        ys=maxy-(np.arange(r0,r1)+.5)*res
        xx,yy=np.meshgrid(xs,ys)
        pts=np.column_stack((xx.ravel(),yy.ravel()))
        hit=np.zeros(len(pts),dtype=bool)
        for ring in valid: hit ^= MplPath(ring,closed=True).contains_points(pts)
        burn[r0:r1,c0:c1] |= hit.reshape(r1-r0,c1-c0)
        if n%100==0:print('rasterized',n,'/',len(records),flush=True)
    return burn

def source_selection(charge):
    active=np.argwhere(charge>.05*charge.max())
    if len(active)==0: raise ValueError('No active sources')
    if len(active)>25:
        stride=int(np.ceil(len(active)/25))
        picked=active[np.arange(0,len(active),stride)]
        scale=float(charge[active[:,0],active[:,1]].sum())/max(float(charge[picked[:,0],picked[:,1]].sum()),1e-12)
    else:
        stride=1;picked=active;scale=1.
    return active,picked,stride,scale

def accumulate(charge,conductance,res,save_progress=False):
    h,w=charge.shape;active,picked,stride,scale=source_selection(charge)
    cost=1/np.clip(conductance,1.,10.)
    print('building graph',h,w,'active',len(active),'picked',len(picked),flush=True)
    adj=impl.build_cost_adjacency_matrix(cost,res_m=res)
    result=np.zeros(h*w,dtype=float);minimum=np.full(h*w,np.inf)
    for i,(r,c) in enumerate(picked):
        d=impl.compute_dijkstra_shortest_distance(cost,[int(r*w+c)],res_m=res,adj_csr=adj)[0]
        np.minimum(minimum,d,out=minimum)
        result+=float(charge[r,c]*scale)*np.exp(-d/15000.)
        if save_progress: print('source',i+1,'/',len(picked),'rowcol',int(r),int(c),flush=True)
    return cost,result.reshape(h,w),minimum.reshape(h,w),active,picked,stride,scale

def main():
    rng=np.random.default_rng(918)
    ch=rng.random((8,9)); cond=1+4*rng.random((8,9))
    _,a,_,_,_,_,_=accumulate(ch,cond,250.)
    b=impl.compute_charge_accessibility_dijkstra(ch,cond,res_m=250.,batch_size=1)
    error=float(np.max(np.abs(a-b)))
    if not np.allclose(a,b,rtol=1e-13,atol=1e-13): raise AssertionError(error)
    print('Synthetic comparison with original Dijkstra max abs error',error,flush=True)
    gpr=np.load(OUT/'gpr_duas_formacoes.npz')
    charge=gpr['coqueiro_media']+gpr['muribeca_media']
    h,w=charge.shape; minx,maxy,res=672500.,9031250.,250.
    rec=read_polygon_shp(BASE/'raw'/'falha_embasamento2.shp')
    burn=rasterize_centres(rec,h,w,minx,maxy,res)
    if not burn.any():raise ValueError('No burned fault pixels')
    dist=distance_transform_edt(~burn)*res
    cond=impl.compute_fault_conductance(dist)
    cost,access,shortest,active,picked,stride,scale=accumulate(charge,cond,res,True)
    if not np.isfinite(cost).all() or not np.isfinite(access).all():raise ValueError('Nonfinite output')
    tmp=OUT/'dijkstra_independente.tmp.npz'
    np.savez_compressed(tmp,fault=burn,cost=cost,access=access,min_cost=shortest,sources=picked,charge=charge)
    with np.load(tmp) as check:
        assert check['access'].shape==(h,w) and np.isfinite(check['access']).all() and np.array_equal(check['sources'],picked)
    os.replace(tmp,OUT/'dijkstra_independente.npz')
    meta={'grid_shape':[h,w], 'resolution_m':res,'n_polygon_records':len(rec),
          'n_fault_pixels_centre_rule':int(burn.sum()),'n_active_charge_cells':len(active),
          'n_selected_sources':len(picked),'selection_stride':stride,'weight_scale_factor':scale,
          'min_step_cost':float(cost.min()),'max_step_cost':float(cost.max()),
          'access_min':float(access.min()),'access_max':float(access.max()),
          'n_graph_edges':None,'synthetic_comparison_max_abs_error':error,
          'caution':'Independent polygon-centre rasterization, not yet compared to rasterio rasterize output.'}
    (OUT/'dijkstra_metadados.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    print('DONE',meta,flush=True)
if __name__=='__main__':main()
