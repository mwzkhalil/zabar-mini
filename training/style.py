"""Estimate izafat evidence from observed train-only word pairs, plus reading-mode conventions."""
from pathlib import Path
from collections import Counter
from data import read
from zabar.marks import *
import json
def style():
    den=Counter();counts=Counter()
    for x in read('realtrain'):
        s,m=parse(x)
        words=list(spans(s))
        for (i,j),(a,b) in zip(words,words[1:]):
            if s[j:a]!=' ':continue
            k=key(s[i:j]+' '+s[a:b])
            den[k]+=1
            if 'ِ' in m[j-1]:counts[k]+=1
    good=sorted(k for k,c in counts.items() if c>=2 and c/den[k]>=.25)
    words={}
    for w in Path(__file__).with_name('reading.txt').read_text(encoding='utf8').split():
        s,m=parse(w)
        words[s]=[tag(t) for t in m]
    return dict(pairs=good,words=words)
if __name__=='__main__':
    p=Path('data/priors.json')
    v=json.loads(p.read_text(encoding='utf8'));v.update(style())
    p.write_text(json.dumps(v,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    print(len(v['words']),len(v['pairs']))
