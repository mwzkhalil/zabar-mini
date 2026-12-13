"""Fit the word-boundary model that recovers written izafat."""
from zabar.marks import key,spans,parse,MAP
from zabar.ez import feats
if __name__=='__main__':
    from collections import Counter
    from sklearn.linear_model import LogisticRegression
    from scipy.sparse import csr_matrix
    import numpy as np
    import json,random
    from pathlib import Path
    from data import read
    rng=random.Random(73)
    def sample(split):
        for x in read(split):
            t,m=parse(x);idx=list(spans(t));words=[t[a:b].translate(MAP) for a,b in idx]
            for i,((a,b),(u,v)) in enumerate(zip(idx,idx[1:])):
                if b-a<2 or t[b:u]!=' ':continue
                positive='ِ' in m[b-1]
                if not positive and split=='realtrain' and rng.random()>.095:continue
                yield feats(words,i),int(positive)
    tr=list(sample('realtrain')); cnt=Counter(v for row,label in tr for v in set(row))
    terms=sorted(v for v,c in cnt.items() if c>=5)
    vocab={v:i for i,v in enumerate(terms)}
    def encode(rows):
        js=[];offset=[0];gold=[]
        for row,y in rows:
            js.extend(vocab[v] for v in row if v in vocab)
            offset.append(len(js));gold.append(y)
        return csr_matrix((np.ones(len(js)),js,offset),shape=(len(rows),len(terms))),np.array(gold)
    x,y=encode(tr)
    print(x.shape,y.sum(),flush=True)
    mod=LogisticRegression(C=1,max_iter=200,solver='liblinear',random_state=73).fit(x,y)
    scoremap={key(k):round(float(v),4) for k,v in zip(terms,mod.coef_[0]) if abs(v)>.10}
    offset=float(mod.intercept_[0])
    dev=list(sample('realdev'))
    actual=np.array([row[1] for row in dev]); z=np.array([offset+sum(scoremap.get(key(v),0.) for v in vals) for vals,label in dev])
    best=(-1,None)
    for th in np.arange(-.5,5.6,.25):
        yes=z>=th;true=int((yes&actual).sum());pr=true/max(yes.sum(),1);rc=true/max(actual.sum(),1);f1=2*pr*rc/max(.00001,pr+rc)
        if pr>=.55 and f1>best[0]:best=(float(f1),float(th))
        if th in (0.,1.,2.,3.,4.,5.):print(th,round(pr,4),round(rc,4),round(f1,4))
    th=best[1] if best[1]!=None else 3.0
    print('Best',best,len(scoremap))
    p=Path('data/priors.json')
    out=json.loads(p.read_text(encoding='utf8'))
    out['ez']={'map':scoremap,'offset':offset-th,'dev_threshold':th}
    p.write_text(json.dumps(out,ensure_ascii=False,separators=(',',':')),encoding='utf8')
