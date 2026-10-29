"""Read this project's float32 Arc/Info Binary Grid with strict checks.

Based on the GDAL Arc/Info Binary Grid format specification. Only the
floating-point, full-tile variant used in this project is supported.
https://gdal.org/en/stable/drivers/raster/arcinfo_grid_format.html
"""
from pathlib import Path
import struct
import numpy as np
from geodesia import utm24s_inverse,sirgas_to_sad69

def read_aig(folder):
    p=Path(folder);h=(p/'hdr.adf').read_bytes(); idx=(p/'w001001x.adf').read_bytes(); data=(p/'w001001.adf').read_bytes()
    if h[:8]!=b'GRID1.2\x00' or struct.unpack_from('>i',h,16)[0]!=2:raise ValueError('Expected float AIG')
    dx,dy=struct.unpack_from('>2d',h,256);ncol,nrow,tw,unknown,th=struct.unpack_from('>5i',h,288)
    minx,miny,maxx,maxy=struct.unpack('>4d',(p/'dblbnd.adf').read_bytes())
    width=int(round((maxx-minx)/dx));height=int(round((maxy-miny)/dy))
    array=np.full((height,width),np.nan,dtype=np.float32)
    nr=int(np.ceil(height/th))
    if len(idx)<100+8*ncol*nr:raise ValueError('Index too short')
    for r in range(nr):
        for c in range(ncol):
            offset,words=struct.unpack_from('>ii',idx,100+8*(r*ncol+c))
            if words==0:continue
            if words*2!=tw*th*4:raise ValueError(f'Unexpected tile length {words}')
            offset*=2
            if struct.unpack_from('>H',data,offset)[0]!=words:raise ValueError('Tile length mismatch')
            v=np.frombuffer(data,dtype='>f4',count=tw*th,offset=offset+2).reshape(th,tw)
            r0,c0=r*th,c*tw;r1,c1=min(height,r0+th),min(width,c0+tw)
            if r0<height and c0<width:array[r0:r1,c0:c1]=v[:r1-r0,:c1-c0]
    array[(array< -1e30)|~np.isfinite(array)]=np.nan
    return array,{'bounds':(minx,miny,maxx,maxy),'pixel_size':(dx,dy),'shape':(height,width)}

def reproject_points(source,info,x,y):
    """Transform UTM 24S pixel centres to SAD69, bilinear sample with nodata."""
    lon,lat=utm24s_inverse(x,y);lon,lat=sirgas_to_sad69(lon,lat)
    minx,miny,maxx,maxy=info['bounds'];dx,dy=info['pixel_size'];h,w=source.shape
    col=(lon-minx)/dx-.5;row=(maxy-lat)/dy-.5
    c0=np.floor(col).astype(int);r0=np.floor(row).astype(int);fx=col-c0;fy=row-r0
    val=np.zeros_like(col,dtype=float);den=np.zeros_like(col,dtype=float)
    for dr,dc,wt in [(0,0,(1-fx)*(1-fy)),(0,1,fx*(1-fy)),(1,0,(1-fx)*fy),(1,1,fx*fy)]:
        rr=r0+dr;cc=c0+dc;valid=(rr>=0)&(rr<h)&(cc>=0)&(cc<w)
        zv=np.full(len(col),np.nan);zv[valid]=source[rr[valid],cc[valid]]
        valid &= np.isfinite(zv);val[valid]+=zv[valid]*wt[valid];den[valid]+=wt[valid]
    return np.divide(val,den,out=np.full_like(val,np.nan),where=den>0)
