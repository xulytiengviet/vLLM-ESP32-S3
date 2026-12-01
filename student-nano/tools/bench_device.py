"""Use on PC connected only to Student-Nano AP. No external network."""
import argparse,json,statistics,urllib.request,time
def get(url,data=None):
    req=urllib.request.Request(url,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as r:return json.load(r)
p=argparse.ArgumentParser();p.add_argument('--url',default='http://192.168.4.1');p.add_argument('--runs',type=int,default=20);a=p.parse_args()
if not 1<=a.runs<=100:raise SystemExit('runs 1..100')
initial=get(a.url+'/api/status')
if initial['fixture'] or initial['psram_heap']!=0:raise SystemExit('not a real zero-PSRAM model')
rows=[]
for length in (8,32,128,223):
    for _ in range(a.runs):
        row=get(a.url+'/api/chat',[19,14,8,24,26]*(length//5)+[19]*(length%5));row['prompt_tokens']=length;rows.append(row)
def p95(x):return sorted(x)[max(0,(95*len(x)+99)//100-1)]
summary={}
for n in (8,32,128,223):
    r=[x for x in rows if x['prompt_tokens']==n];rate=[x['decode_tok_s'] for x in r if x['generated']>1]
    summary[n]={'runs':len(r),'median_decode_tok_s':statistics.median(rate) if rate else None,'valid_speed_runs':len(rate),'p95_e2e_ms':p95([x['e2e_ms'] for x in r]),'min_free_internal':min(x['min_free_internal'] for x in r)}
print(json.dumps({'initial':initial,'final':get(a.url+'/api/status'),'summary':summary,'runs':rows},indent=2))
