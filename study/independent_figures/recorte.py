"""Mask for figures; the bundled fallback is NOT a proven basin boundary.

To replace the fallback, supply BOUNDARY_GEOJSON: one RFC 7946 Polygon or
MultiPolygon in longitude/latitude, already selected for the intended domain.
No network access or automatic download of a governmental layer is implied.
"""
from pathlib import Path as P
import os, json
import numpy as np
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from geodesia import read_polygon_shp,utm24s,utm24s_inverse

HERE=P(__file__).resolve().parent
SOURCE=os.environ.get('BOUNDARY_GEOJSON')

def _closed(a):
    a=np.asarray(a,dtype=float)[:,:2]
    if len(a)<4 or not np.isfinite(a).all(): raise ValueError('Invalid ring')
    if not np.allclose(a[0],a[-1]):a=np.vstack([a,a[0]])
    return a

def _orient(a,positive):
    signed=np.sum(a[:-1,0]*a[1:,1]-a[1:,0]*a[:-1,1])
    return a if (signed>0)==positive else a[::-1].copy()

if SOURCE:
    data=json.loads(P(SOURCE).read_text(encoding='utf-8'))
    if data.get('type')=='FeatureCollection':
        if len(data['features'])!=1:raise ValueError('Selecione uma única feição Polygon/MultiPolygon antes de fornecer o GeoJSON.')
        data=data['features'][0]
    if data.get('type')=='Feature':data=data['geometry']
    typ=data.get('type'); raw=data.get('coordinates')
    if typ=='Polygon':raw=[raw]
    elif typ!='MultiPolygon':raise ValueError('GeoJSON deve conter Polygon ou MultiPolygon')
    polygons=[]
    for polygon in raw:
        rings=[]
        for j,r in enumerate(polygon):
            a=_closed(r)
            if np.any(np.abs(a[:,0])>180) or np.any(np.abs(a[:,1])>90):raise ValueError('Esperado GeoJSON em longitude/latitude (RFC 7946)')
            x,y=utm24s(a[:,0],a[:,1]);rings.append(_orient(np.column_stack((x,y)),j==0))
        polygons.append(rings)
    LABEL='Recorte informado pelo usuário; confirmar metadados e extensão'
else:
    records=read_polygon_shp(HERE.parent/'boundary'/'mascara_area.shp')
    assert len(records)==1 and len(records[0])==2
    polygons=[[_orient(_closed(records[0][1]),True)]]
    LABEL='Recorte operacional aproximado — limite da bacia não confirmado'

all_xy=np.concatenate([p[0] for p in polygons])
def contains(x,y):
    x,y=np.broadcast_arrays(np.asarray(x,dtype=float),np.asarray(y,dtype=float))
    pts=np.c_[x.ravel(),y.ravel()];result=np.zeros(len(pts),dtype=bool)
    for rings in polygons:
        here=Path(rings[0]).contains_points(pts,radius=1e-7)
        for hole in rings[1:]:here &= ~Path(hole).contains_points(pts,radius=-1e-7)
        result |= here
    return result.reshape(x.shape)

def compound_km():
    paths=[]
    for rings in polygons:
        for ring in rings:
            a=ring/1000
            codes=np.full(len(a),Path.LINETO,dtype=np.uint8);codes[0]=Path.MOVETO;codes[-1]=Path.CLOSEPOLY
            paths.append(Path(a,codes))
    return Path.make_compound_path(*paths)

def clip_artist(artist,ax):
    patch=PathPatch(compound_km(),transform=ax.transData,facecolor='none',edgecolor='none')
    artist.set_clip_path(patch)
    return artist

def decorate(ax):
    ax.set_facecolor('white')
    old_imshow=ax.imshow
    def masked_imshow(*args,**kwargs):
        return clip_artist(old_imshow(*args,**kwargs),ax)
    ax.imshow=masked_imshow
    for rings in polygons:
        for ring in rings:
            ax.plot(ring[:,0]/1000,ring[:,1]/1000,lw=.75,color='#253a4a',zorder=8)

def grid_mask(shape=(1407,1096)):
    rows,cols=shape
    x=672500+(np.arange(cols)+.5)*250
    y=9031250-(np.arange(rows)+.5)*250
    xx,yy=np.meshgrid(x,y)
    return contains(xx,yy)

def as_geojson():
    coords=[]
    for poly in polygons:
        rr=[]
        for p in poly:
            lo,la=utm24s_inverse(p[:,0],p[:,1]);rr.append(np.c_[lo,la].tolist())
        coords.append(rr)
    geometry={'type':'Polygon','coordinates':coords[0]} if len(coords)==1 else {'type':'MultiPolygon','coordinates':coords}
    return {'type':'Feature','properties':{'descricao':LABEL,'crs_origem':'SAD69 (arquivo de projeto)' if not SOURCE else 'GeoJSON fornecido'},'geometry':geometry}
