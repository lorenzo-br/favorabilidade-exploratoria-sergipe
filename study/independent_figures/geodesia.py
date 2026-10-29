"""Limited geodesy for auditing the historical Sergipe fault input.

Only EPSG:4674 -> EPSG:31984 and EPSG:4618 -> EPSG:4674 via the
EPSG 15485 geocentric translations are implemented. Do not substitute
this for a general CRS library. Inputs are lon/lat in degrees.
"""
import numpy as np
import struct
from pathlib import Path

def utm24s(lon,lat):
    lon=np.deg2rad(np.asarray(lon,dtype=float));lat=np.deg2rad(np.asarray(lat,dtype=float))
    a=6378137.;f=1/298.257222101;e2=f*(2-f);ep2=e2/(1-e2);k=.9996
    n=a/np.sqrt(1-e2*np.sin(lat)**2);t=np.tan(lat)**2;c=ep2*np.cos(lat)**2
    aa=(lon-np.deg2rad(-39.))*np.cos(lat)
    m=a*((1-e2/4-3*e2**2/64-5*e2**3/256)*lat
       -(3*e2/8+3*e2**2/32+45*e2**3/1024)*np.sin(2*lat)
       +(15*e2**2/256+45*e2**3/1024)*np.sin(4*lat)
       -(35*e2**3/3072)*np.sin(6*lat))
    x=500000+k*n*(aa+(1-t+c)*aa**3/6+(5-18*t+t*t+72*c-58*ep2)*aa**5/120)
    y=10000000+k*(m+n*np.tan(lat)*(aa**2/2+(5-t+9*c+4*c*c)*aa**4/24+(61-58*t+t*t+600*c-330*ep2)*aa**6/720))
    return x,y

def sad69_to_sirgas(lon,lat):
    lo=np.deg2rad(np.asarray(lon,dtype=float));la=np.deg2rad(np.asarray(lat,dtype=float))
    a=6378160.; f=1/298.25; e=f*(2-f);N=a/np.sqrt(1-e*np.sin(la)**2)
    X=N*np.cos(la)*np.cos(lo)-67.35
    Y=N*np.cos(la)*np.sin(lo)+3.88
    Z=N*(1-e)*np.sin(la)-38.22
    a2=6378137.;f2=1/298.257222101;e2=f2*(2-f2);p=np.hypot(X,Y)
    lat2=np.arctan2(Z,p*(1-e2))
    for _ in range(7):
        n2=a2/np.sqrt(1-e2*np.sin(lat2)**2)
        lat2=np.arctan2(Z+e2*n2*np.sin(lat2),p)
    return np.rad2deg(np.arctan2(Y,X)),np.rad2deg(lat2)

def utm24s_inverse(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    a=6378137.;f=1/298.257222101;e2=f*(2-f);ep2=e2/(1-e2);k=.9996
    m=(y-10000000)/k
    mu=m/(a*(1-e2/4-3*e2**2/64-5*e2**3/256))
    e1=(1-np.sqrt(1-e2))/(1+np.sqrt(1-e2))
    fp=mu+(3*e1/2-27*e1**3/32)*np.sin(2*mu)+(21*e1**2/16-55*e1**4/32)*np.sin(4*mu)+(151*e1**3/96)*np.sin(6*mu)+(1097*e1**4/512)*np.sin(8*mu)
    sin=np.sin(fp);cos=np.cos(fp);tan=np.tan(fp)
    n=a/np.sqrt(1-e2*sin*sin);r=a*(1-e2)/(1-e2*sin*sin)**1.5
    t=tan*tan;c=ep2*cos*cos;d=(x-500000)/(n*k)
    lat=fp-(n*tan/r)*(d*d/2-(5+3*t+10*c-4*c*c-9*ep2)*d**4/24+(61+90*t+298*c+45*t*t-252*ep2-3*c*c)*d**6/720)
    lon=np.deg2rad(-39.)+(d-(1+2*t+c)*d**3/6+(5-2*c+28*t-3*c*c+8*ep2+24*t*t)*d**5/120)/cos
    return np.rad2deg(lon),np.rad2deg(lat)

def sirgas_to_sad69(lon,lat):
    lo=np.deg2rad(np.asarray(lon,dtype=float));la=np.deg2rad(np.asarray(lat,dtype=float))
    a=6378137.;f=1/298.257222101;e=f*(2-f);n=a/np.sqrt(1-e*np.sin(la)**2)
    X=n*np.cos(la)*np.cos(lo)+67.35
    Y=n*np.cos(la)*np.sin(lo)-3.88
    Z=n*(1-e)*np.sin(la)+38.22
    a2=6378160.;f2=1/298.25;e2=f2*(2-f2);p=np.hypot(X,Y)
    lat2=np.arctan2(Z,p*(1-e2))
    for _ in range(7):
        n2=a2/np.sqrt(1-e2*np.sin(lat2)**2)
        lat2=np.arctan2(Z+e2*n2*np.sin(lat2),p)
    return np.rad2deg(np.arctan2(Y,X)),np.rad2deg(lat2)

def read_polygon_shp(path):
    """Parse Polygon records from ESRI .shp and transform their coordinates."""
    b=Path(path).read_bytes()
    if struct.unpack_from('>i',b,0)[0] != 9994: raise ValueError('Not ESRI Shapefile')
    if struct.unpack_from('<i',b,32)[0] != 5: raise ValueError('Expected polygon shape type')
    pos=100;records=[]
    while pos<len(b):
        recno,words=struct.unpack_from('>2i',b,pos);p=pos+8;end=p+2*words
        if end>len(b): raise ValueError('Truncated record')
        typ=struct.unpack_from('<i',b,p)[0]
        if typ==0: records.append([]);pos=end;continue
        if typ!=5: raise ValueError('Unsupported shape record')
        nparts,npoints=struct.unpack_from('<2i',b,p+36)
        inds=np.frombuffer(b,dtype='<i4',count=nparts,offset=p+44).tolist()+[npoints]
        xy=np.frombuffer(b,dtype='<f8',count=2*npoints,offset=p+44+4*nparts).reshape(-1,2)
        lo,la=sad69_to_sirgas(xy[:,0],xy[:,1]);x,y=utm24s(lo,la)
        pts=np.column_stack([x,y]);records.append([pts[inds[i]:inds[i+1]] for i in range(nparts)])
        pos=end
    return records
