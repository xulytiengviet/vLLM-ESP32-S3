"""Offline exporter. No checkpoint or proprietary converter is redistributed."""
import argparse, json, pathlib, hashlib, math
import numpy as np

D,V,L,T,F=96,286,4,256,256
shapes={'emb.weight':(V,D),'pos.weight':(T,D),'norm.weight':(D,)}
for i in range(L):
    for k,s in {'n1.weight':(D,), 'n2.weight':(D,), 'qkv.weight':(3*D,D),'o.weight':(D,D),'up.weight':(F,D),'down.weight':(D,F)}.items():shapes[f'layers.{i}.{k}']=s
def key(n):return n.replace('.','_')
def literal(v):
    s=format(float(v),'.9g')
    return s+('' if '.' in s or 'e' in s else '.0')+'f'
def array(f,typ,name,a):
    f.write(f'alignas(4) static const {typ} {name}[{a.size}] = {{\n')
    vals=a.flatten()
    for i in range(0,len(vals),24):
        f.write(','.join(literal(v) if typ=='float' else str(int(v)) for v in vals[i:i+24])+',\n')
    f.write('};\n')
def main():
    p=argparse.ArgumentParser();p.add_argument('--artifacts',type=pathlib.Path);p.add_argument('--fixture',action='store_true');p.add_argument('--out',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]/'main/student_weights.h');a=p.parse_args()
    if a.fixture==bool(a.artifacts):p.error('choose exactly one of --fixture or --artifacts')
    rng=np.random.default_rng(42);meta=None;src=None;digest='synthetic-test-only'
    if not a.fixture:
        npz=a.artifacts/'student-trit.npz';manifest=a.artifacts/'trit-manifest.json';meta=json.loads(manifest.read_text());src=np.load(npz,allow_pickle=False);digest=hashlib.sha256(npz.read_bytes()).hexdigest()
        if set(src.files)!=set(shapes) or set(meta)!=set(shapes):raise ValueError('unexpected tensors')
    a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix('.tmp')
    payload=0
    with tmp.open('w') as f:
        f.write('#pragma once\n#include <stdint.h>\nnamespace SW {\n')
        f.write(f'static constexpr bool fixture = {str(a.fixture).lower()};\nstatic constexpr char source_sha[]="{digest}";\n')
        for n,shape in shapes.items():
            name=key(n);size=math.prod(shape);matrix=len(shape)==2 and n.startswith('layers.')
            if matrix:
                if a.fixture:q=rng.integers(-1,2,size=size,dtype=np.int8);scale=.015
                else:
                    m=meta[n];b=src[n]
                    if m['format']!='trit5' or tuple(m['shape'])!=shape or m['n']!=size or b.dtype!=np.uint8 or b.shape!=((size+4)//5,) or np.any(b>242):raise ValueError(n)
                    scale=float(m['scale']);q=((b[:,None].astype(np.int32)//np.array([1,3,9,27,81]))%3-1).reshape(-1)[:size]
                if not math.isfinite(scale) or scale<=0:raise ValueError(n)
                # 2-bit direct lanes: 0=-1, 1=0, 2=+1; row width divisible by four.
                lanes=(q.astype(np.uint8)+1).reshape(-1,4);packed=(lanes[:,0]|lanes[:,1]<<2|lanes[:,2]<<4|lanes[:,3]<<6)
                array(f,'uint8_t',name,packed);f.write(f'static constexpr float {name}_scale={literal(scale)};\n');payload+=packed.nbytes+4
            else:
                if a.fixture:w=np.ones(shape,np.float32) if len(shape)==1 else rng.normal(0,.02,shape).astype(np.float32)
                else:
                    w=src[n]
                    if meta[n]['format']!='fp32' or tuple(meta[n]['shape'])!=shape or w.shape!=shape or w.dtype!=np.float32 or not np.isfinite(w).all():raise ValueError(n)
                array(f,'float',name,w);payload+=w.nbytes
        f.write('}\n')
    tmp.replace(a.out)
    print(json.dumps({'fixture':a.fixture,'source_sha256':digest,'weight_payload_bytes':payload,'params':sum(math.prod(s) for s in shapes.values())}))
if __name__=='__main__':main()
