"""Minimal reader for the two verified, uncompressed float64 GeoTIFFs.

Fails closed for any other TIFF layout; georeferencing is taken from tags.
"""
import struct
from pathlib import Path
import numpy as np

def read_geotiff(path):
    raw=Path(path).read_bytes()
    if raw[:4] != b'II*\x00':
        raise ValueError('Expected little-endian TIFF version 42')
    off=struct.unpack_from('<I',raw,4)[0]
    n=struct.unpack_from('<H',raw,off)[0]
    types={1:('B',1),2:('s',1),3:('H',2),4:('I',4),12:('d',8)}
    tags={}
    for i in range(n):
        pos=off+2+12*i
        tag,typ,count,value=struct.unpack_from('<HHII',raw,pos)
        if typ not in types: continue
        fmt,sz=types[typ]; total=sz*count
        data=raw[pos+8:pos+8+total] if total<=4 else raw[value:value+total]
        if len(data)!=total: raise ValueError(f'Truncated TIFF tag {tag}')
        tags[tag]=data.rstrip(b'\0').decode('ascii') if typ==2 else struct.unpack('<'+str(count)+fmt,data)
    w,h=tags[256][0],tags[257][0]
    if tags[258]!=(64,) or tags[259]!=(1,) or tags[339]!=(3,) or tags[277]!=(1,) or tags[278]!=(1,):
        raise ValueError('Unsupported TIFF sample or strip encoding')
    offsets,lengths=tags[273],tags[279]
    if len(offsets)!=h or len(lengths)!=h or any(n != w*8 for n in lengths):
        raise ValueError('Unexpected TIFF strip layout')
    arr=np.empty((h,w),dtype=np.float64)
    for i,(p,nbytes) in enumerate(zip(offsets,lengths)):
        arr[i] = np.frombuffer(raw,dtype='<f8',count=w,offset=p)
    scale=tags[33550];tie=tags[33922]
    if scale[:2]!=(250.,250.) or tie[:3]!=(0.,0.,0.) or 31984 not in tags[34735]:
        raise ValueError('Unexpected grid georeferencing or CRS')
    bounds=(tie[3],tie[4]-h*scale[1],tie[3]+w*scale[0],tie[4])
    return arr,bounds
