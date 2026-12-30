import json,gzip,sys,time
sys.path.insert(0,'.')
import requests; requests.packages.urllib3.disable_warnings()
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from urllib.parse import urlparse
from pipeline.veri_guvenlik import UniversitySession
c=json.load(open('data/chunks.json')); k=json.load(open('data/knowledge_base.json'))
used={u.split('#')[0] for x in c for u in [x['source_url'],*x.get('alt_urls',[])]}
html=sorted({r['url'].split('#')[0] for r in k if r['icerik_tipi']=='html'}&used)
hosts=defaultdict(list)
for u in html: hosts[urlparse(u).netloc].append(u)
def host(urls):
    s=UniversitySession(); s.headers['User-Agent']='Mozilla/5.0'; o={}
    for u in urls:
        try:
            r=s.get(u,timeout=20,verify=False); o[u]={'kod':r.status_code,'son':r.url,'tur':r.headers.get('content-type'),'html':r.text,'enc':r.encoding}
        except Exception as e: o[u]={'hata':f'{type(e).__name__}: {e}'[:300]}
    return o
out={}; t=time.time()
with ThreadPoolExecutor(12) as p:
    for o in p.map(host,hosts.values()): out.update(o)
print('sure',time.time()-t,len(out),sum('hata' in v for v in out.values()))
for g in ['https://docs.google.com/spreadsheets/d/1oiPS4DQhZK3_b0IFFvKhqp9AIksoXYSr/export?format=csv&gid=1759041319','https://docs.google.com/robots.txt']:
    try:
        r=requests.get(g,timeout=30); out[g]={'kod':r.status_code,'son':r.url,'html':r.text,'tur':r.headers.get('content-type')}
    except Exception as e: out[g]={'hata':str(e)[:300]}
for u,v in out.items():
    if 'hata' in v or v['kod']!=200: print(u,v.get('kod'),v.get('hata'))
gzip.open('ham.json.gz','wt',encoding='utf-8').write(json.dumps(out,ensure_ascii=False))
