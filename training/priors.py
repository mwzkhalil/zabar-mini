"""Compact train-only word statistics. The two annotation styles are estimated separately."""
from data import read
from zabar.marks import *
from collections import defaultdict
from pathlib import Path
import json

def make():
    full=defaultdict(Counter)
    sparse=defaultdict(lambda:defaultdict(Counter))
    total=Counter()
    for text in read('train'):
        s,m=parse(text)
        for i,j in spans(s):
            w=s[i:j].translate(MAP)
            full[w][tuple(tag(x) for x in m[i:j])]+=1
    for text in read('realtrain'):
        s,m=parse(text)
        for i,j in spans(s):
            w=s[i:j].translate(MAP)
            total[w]+=1
            for p,x in enumerate(m[i:j]):
                if x and tag(x) in (1,2,3,5,6,7,8,9):sparse[w][p][tag(x)]+=1
    d={};r={};seen={}
    for w,c in full.items():
        pattern,n=c.most_common(1)[0]
        if n>=2 and n/sum(c.values())>=.70:
            d[key(w)]=[list(pattern),min(n,50)];seen[key(w)]=w
    for w,idx in sparse.items():
        for i,c in idx.items():
            b,n=c.most_common(1)[0]
            if n<3 or n/sum(c.values())<.70:continue
            r.setdefault(key(w),[]).append([i,b,min(n,50),round(n/total[w],3)])
            if key(w) in seen and seen[key(w)]!=w:raise ValueError('hash collision')
            seen[key(w)]=w
    print('dense priors',len(d),'sparse priors',len(r))
    return dict(dense=d,sparse=r)
if __name__=='__main__':
    Path('data/priors.json').write_text(json.dumps(make(),ensure_ascii=False,separators=(',',':')),encoding='utf8')
