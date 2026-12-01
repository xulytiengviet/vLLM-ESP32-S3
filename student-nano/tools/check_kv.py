"""Host numerical check; requires authorized checkpoint + Student source and torch."""
import argparse, sys, pathlib, json, hashlib
import torch, numpy as np
from torch.nn import functional as F
p=argparse.ArgumentParser();p.add_argument('--student',required=True);p.add_argument('--artifacts',required=True,type=pathlib.Path);a=p.parse_args()
sys.path.insert(0,a.student)
from infer import load_packed
torch.set_num_threads(2);m=load_packed(a.artifacts);weights=m.state_dict();meta=json.loads((a.artifacts/'trit-manifest.json').read_text());data=np.load(a.artifacts/'student-trit.npz',allow_pickle=False);payload=n=0
for k,w in weights.items():
    b=data[k];n+=w.numel()
    if meta[k]['format']=='trit5':
        q=((b[:,None].astype(np.int32)//np.array([1,3,9,27,81]))%3-1).reshape(-1)[:w.numel()]
        l=(q.astype(np.uint8)+1).reshape(-1,4);packed=l[:,0]|l[:,1]<<2|l[:,2]<<4|l[:,3]<<6
        back=((packed[:,None]>>np.array([0,2,4,6]))&3).reshape(-1).astype(np.int32)-1
        assert np.array_equal(q,back);payload+=packed.nbytes+4
    else:payload+=b.nbytes
def kv(x):
    s=x.abs().max().clamp_min(7e-12)/7
    return (torch.sign(x)*torch.floor(x.abs()/s+0.5)).clamp(-7,7)*s
@torch.no_grad()
def simulate(ids):
    K=[[] for _ in range(4)];V=[[] for _ in range(4)];ys=[]
    for pos,t in enumerate(ids):
        x=m.emb.weight[t]+m.pos.weight[pos]
        for l,b in enumerate(m.layers):
            q,k,v=b.qkv(b.n1(x)).chunk(3);K[l].append(kv(k));V[l].append(kv(v))
            k=torch.stack(K[l]).reshape(-1,4,24).transpose(0,1);v=torch.stack(V[l]).reshape(-1,4,24).transpose(0,1)
            a=(k*q.reshape(4,1,24)).sum(-1)/24**.5;o=(a.softmax(-1).unsqueeze(-1)*v).sum(1).reshape(96)
            x=x+b.o(o);x=x+b.down(F.gelu(b.up(b.n2(x))))
        ys.append(F.linear(m.norm(x),m.emb.weight))
    return torch.stack(ys)
rng=np.random.default_rng(42);results=[]
for size in (8,32,128,256):
    ids=[283]+rng.integers(0,283,size-1).tolist();y=simulate(ids);ref=m(torch.tensor([ids]))[0].detach()
    results.append({'context':size,'top1_agreement':float((y.argmax(-1)==ref.argmax(-1)).float().mean()),'mean_abs_logit_error':float((y-ref).abs().mean()),'max_abs_logit_error':float((y-ref).abs().max())})
print(json.dumps({'checkpoint_sha256':hashlib.sha256((a.artifacts/'student-trit.npz').read_bytes()).hexdigest(),'parameters':n,'repacked_weight_payload_bytes':payload,'repack_exact':True,'protocol':'PyTorch incremental INT4 cache emulation vs packed Trit full attention; seeded random token IDs, not Vietnamese quality or C++/MCU speed','results':results},indent=2))
