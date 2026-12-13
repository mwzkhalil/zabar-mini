"""Compute the word evidence used for calibrated decoding. No test sentences are used."""
import json
from pathlib import Path
from collections import defaultdict,Counter
from zabar.marks import spans,tag,key,parse,canonical,MAP
from data import read
def statistics(rows):
    stats=defaultdict(Counter)
    for row in rows:
        s,m=parse(row)
        for i,j in spans(s):
            w=s[i:j].translate(MAP)
            stats[w][tuple(tag(a) for a in m[i:j])]+=1
    return stats
def calculate():
    seen=set()
    for t in read('realtrain'):seen.update(canonical(t).split())
    dense=statistics(read('train'))
    lex=statistics(read('lex'))
    d={key(k):[[list(t),freq/sum(v.values())] for t,freq in v.items()] for k,v in dense.items()}
    words=[w for w in lex if w in seen and w not in dense]
    h={key(w):list(map(list,lex[w])) for w in words}
    if len(h)+len(d)!=len(words)+len(dense) or set(h).intersection(d):raise ValueError('Key collision')
    print('empirical, lexical',len(d),len(h))
    return dict(empirical=d,candidates=h)
if __name__=='__main__':
    p=Path('data/priors.json')
    data=json.loads(p.read_text(encoding='utf8'))
    data.update(calculate())
    p.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf8')
