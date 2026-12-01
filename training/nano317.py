"""Nano-317K reference training. Public fixture is UTF-8 literal, NOT CVNSS quality evidence."""
import argparse, collections, hashlib, json, math, pathlib, random, subprocess, unicodedata
import torch
from torch import nn
from torch.nn import functional as F
V,D,L,H,K,T,FF=286,96,4,4,1,256,256
BOS,EOS,PAD=283,284,285
class Linear(nn.Linear):
    ternary=False
    def forward(self,x):
        w=self.weight
        if self.ternary:
            s=w.detach().abs().mean().clamp_min(1e-8)
            w=w+(s*(w/s).round().clamp(-1,1)-w).detach()
        return F.linear(x,w)
def rope(x,offset=0):
    t=x.size(-2); h=x.size(-1)
    freq=10000**(-torch.arange(0,h,2,device=x.device,dtype=torch.float32)/h)
    a=torch.arange(offset,offset+t,device=x.device,dtype=torch.float32)[:,None]*freq
    c,s=a.cos().to(x.dtype),a.sin().to(x.dtype)
    u,v=x[...,0::2],x[...,1::2]
    return torch.stack((u*c-v*s,u*s+v*c),-1).flatten(-2)
def kv4(x):
    s=x.detach().abs().amax(-1,keepdim=True).clamp_min(7e-12)/7
    return x+(s*(x/s).round().clamp(-7,7)-x).detach()
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1=nn.RMSNorm(D,eps=1e-6); self.n2=nn.RMSNorm(D,eps=1e-6)
        self.q=Linear(D,D,bias=False); self.k=Linear(D,D//H,bias=False)
        self.v=Linear(D,D//H,bias=False); self.o=Linear(D,D,bias=False)
        self.up=Linear(D,FF,bias=False); self.down=Linear(FF,D,bias=False)
    def forward(self,x,cache4=False):
        b,t,d=x.shape; y=self.n1(x)
        q=rope(self.q(y).view(b,t,H,D//H).transpose(1,2))
        k=rope(self.k(y).view(b,t,K,D//H).transpose(1,2))
        v=self.v(y).view(b,t,K,D//H).transpose(1,2)
        if cache4: k,v=kv4(k),kv4(v)
        a=F.scaled_dot_product_attention(q,k.repeat_interleave(H//K,1),v.repeat_interleave(H//K,1),is_causal=True)
        x=x+self.o(a.transpose(1,2).reshape(b,t,d))
        return x+self.down(F.gelu(self.up(self.n2(x))))
class Nano(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(V,D); self.blocks=nn.ModuleList(Block() for _ in range(L))
        self.norm=nn.RMSNorm(D,eps=1e-6); self.cache4=False
        for m in self.modules():
            if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,std=.02)
        assert sum(p.numel() for p in self.parameters())==317088
    def trit(self,on):
        for m in self.modules():
            if isinstance(m,Linear): m.ternary=on
    def forward(self,x):
        if x.size(1)>T: raise ValueError('context overflow')
        x=self.emb(x)
        for block in self.blocks: x=block(x,self.cache4)
        return F.linear(self.norm(x),self.emb.weight)
def literal(s):
    return [26 if b==32 else 27+b for b in unicodedata.normalize('NFC',s).encode('utf-8')]
def fixture():
    # Distinct prompts/source groups; tiny synthetic literal-only software test.
    rows=[]
    for split,places in [('train',['nhà','lớp','vườn','sân']),('dev',['phố','bếp']),('test',['trường','chợ'])]:
        for place in places:
            for task,prompt,cands in [('accent',f'Ở {place}, em doc ',['sách','sạch']),('deletion',f'Ở {place}, em uống ',['nước','nược'])]:
                rows.append(dict(split=split,group=place,task=task,prompt_ids=literal(prompt),candidates=[literal(c) for c in cands],gold=0))
    return rows
def load(path):
    rows=fixture() if path is None else [json.loads(s) for s in pathlib.Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]
    groups={}; seen=set(); sets={s:[] for s in ('train','dev','test')}
    def ids(a):
        return isinstance(a,list) and bool(a) and all(type(i) is int and 0<=i<=282 for i in a)
    for row in rows:
        s,g,task,p,c,y=(row[k] for k in ('split','group','task','prompt_ids','candidates','gold'))
        if s not in sets or not isinstance(g,str) or not g or task not in ('accent','deletion','collision','intent'): raise ValueError('metadata')
        if not ids(p) or not isinstance(c,list) or not 2<=len(c)<=16 or not all(ids(x) for x in c) or len({tuple(x) for x in c})!=len(c) or type(y) is not int or not 0<=y<len(c): raise ValueError('candidate schema')
        if max(len(x) for x in c)+len(p)+2>T: raise ValueError('context overflow')
        if g in groups and groups[g]!=s: raise ValueError('source group leakage')
        groups[g]=s
        key=(task,tuple(p))
        if key in seen: raise ValueError('duplicate prompt')
        seen.add(key); sets[s].append(row)
    if not all(sets.values()): raise ValueError('empty split')
    digest=hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return sets,digest
def scores(m,row,device):
    p=row['prompt_ids']; cs=row['candidates']
    seq=[[BOS]+p+c+[EOS] for c in cs]
    a=nn.utils.rnn.pad_sequence([torch.tensor(x) for x in seq],batch_first=True,padding_value=PAD).to(device)
    lp=m(a[:,:-1]).log_softmax(-1).gather(-1,a[:,1:,None]).squeeze(-1)
    return torch.stack([lp[i,len(p):len(p)+len(c)+1].mean() for i,c in enumerate(cs)])
def counts(rows):
    return collections.Counter((r['task'],tuple(r['candidates'][r['gold']])) for r in rows)
@torch.no_grad()
def evaluate(m,rows,base,device):
    m.eval(); metrics={}
    for r in rows:
        task=r['task']; a=metrics.setdefault(task,dict(n=0,frequency_correct=0,model_correct=0))
        freq=[base[(task,tuple(c))] for c in r['candidates']]
        # Stable candidate-token order resolves ties, never gold index.
        b=max(range(len(freq)),key=lambda i:(freq[i],tuple(r['candidates'][i])))
        pred=int(scores(m,r,device).argmax())
        a['n']+=1; a['frequency_correct']+=int(b==r['gold']); a['model_correct']+=int(pred==r['gold'])
    return metrics
def export(m,out):
    import numpy as np
    obj={}; manifest={}
    for n,w in m.state_dict().items():
        w=w.detach().cpu().float()
        if isinstance(m.get_submodule(n.rsplit('.',1)[0]),Linear):
            s=w.abs().mean().clamp_min(1e-8); q=(w/s).round().clamp(-1,1).to(torch.int8).numpy().reshape(-1)+1
            assert q.size%4==0
            a=q.astype(np.uint8).reshape(-1,4); obj[n]=a[:,0]|(a[:,1]<<2)|(a[:,2]<<4)|(a[:,3]<<6)
            manifest[n]=dict(shape=list(w.shape),format='trit2',scale=float(s))
        else:
            obj[n]=w.numpy(); manifest[n]=dict(shape=list(w.shape),format='fp32')
    np.savez(out/'nano317-trit.npz',**obj)
    (out/'tensor-manifest.json').write_text(json.dumps(manifest,indent=2))
    return sum(a.nbytes for a in obj.values())+4*sum(x['format']=='trit2' for x in manifest.values())
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data');p.add_argument('--out',default='/tmp/nano317')
    p.add_argument('--steps',type=int,default=20);p.add_argument('--qat-steps',type=int,default=10)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args()
    if min(a.steps,a.qat_steps)<1: p.error('positive step counts required')
    torch.set_num_threads(2);torch.manual_seed(a.seed);random.seed(a.seed)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    data,digest=load(a.data);base=counts(data['train']);out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    model=Nano().to(a.device); report=dict(mode='literal-software-fixture' if not a.data else 'user-supplied-encoded-candidates',dataset_sha256=digest,seed=a.seed,torch=torch.__version__,device=a.device,parameters=317088,steps=a.steps,qat_steps=a.qat_steps,split_counts={k:len(v) for k,v in data.items()})
    try: report['git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    except Exception: report['git_commit']=None
    # Compare equal-budget branches starting from identical FP32 initialization after warmup.
    def fit(m,steps,lr,seed):
        rng=random.Random(seed);opt=torch.optim.AdamW(m.parameters(),lr=lr)
        m.train()
        for _ in range(steps):
            r=rng.choice(data['train']);opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(scores(m,r,a.device)[None],torch.tensor([r['gold']],device=a.device))
            loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
    fit(model,a.steps,3e-4,a.seed)
    import copy
    fp=copy.deepcopy(model);fit(fp,a.qat_steps,1e-4,a.seed+1)
    model.trit(True);model.cache4=True;fit(model,a.qat_steps,1e-4,a.seed+1)
    for name,m in [('fp32',fp),('trit_int4',model)]:
        report[name]={s:evaluate(m,data[s],base,a.device) for s in ('dev','test')}
    torch.save(model.state_dict(),out/'nano317.pt')
    report['weight_payload_bytes']=export(model,out)
    report['weights_sha256']=hashlib.sha256((out/'nano317-trit.npz').read_bytes()).hexdigest()
    report['stable']=False
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__': main()
