"""Prepare a fixed annotated test, an editorial audit and weak training labels locally."""
from pathlib import Path
import re,json,random,xml.etree.ElementTree as ET
from collections import Counter,defaultdict
from zabar.marks import *
def txt(fn):
    return Path('aud/data',fn+'.txt').read_text(encoding='utf-8-sig')
def document(fn):
    x=re.findall(r'([^<>\s]+)<[A-Z]+>',txt(fn))
    return ' '.join(x)
def sentences(s):
    return [x.strip() for x in re.split(r'(?<=[۔؟!])\s+',s) if x.strip()]
def write(fn,a):
    with Path('data',fn+'.jsonl').open('w',encoding='utf8') as f:
        for line in a:f.write(json.dumps(line,ensure_ascii=False)+'\n')
def lexicon():
    lex=[]
    for row in txt('PronLexicon').splitlines():
        vals=row.split('\t')
        if len(vals)<3:continue
        w,p,d=vals[:3]
        if len(p)!=len(d) or len(w)<2 or len(w)>28 or not all(ur(c) or c==' ' for c in w) or not all(c in ' X'+CORE for c in d):continue
        if len(w.split())>3 or 'کمپنی' in w or 'لمیٹڈ' in w or 'پرائیویٹ' in w: continue
        seq=[];i=0
        for c in w:
            if i==len(p) or p[i]!=c:break
            v=d[i].replace('X','').strip()
            if len(p)>len(w) and i+1<len(p) and p[i+1]==c and v=='ْ' and d[i+1] in 'X'+VOW:
                i+=1;v=SH+d[i].replace('X','')
            seq.append(c+v)
            i+=1
        if i!=len(p) or len(seq)!=len(w): continue
        if not any(z in d for z in CORE):continue
        lex.append(''.join(seq))
    return sorted(set(lex))
def grams(t,k=7):
    words=canonical(t).split()
    return zip(*(words[n:] for n in range(k)))
def primary():
    test=document('Test/TestCorpus')
    assert len(test.split())==10143
    test_sent=sentences(test)
    test_hashes={canonical(x) for x in test_sent}
    testgrams=set(grams(test))
    raw=sentences(document('PronCorpus'))
    train,dev=[],[]
    for x in raw:
        v=canonical(x)
        if v in test_hashes or testgrams.intersection(grams(x)):continue
        (dev if int(digest(v)[:8],16)%10==0 else train).append(x)
    lex=lexicon()
    write('train',train);write('dev',dev);write('test',test_sent);write('lex',lex)
    vals=dict(train_sentences=len(train),train_words=sum(len(x.split()) for x in train),dev_sentences=len(dev),test_sentences=len(test_sent),test_tokens=len(test.split()),excluded=len(raw)-len(train)-len(dev),lexicon=len(lex))
    print(vals,flush=True)
    return testgrams|set(grams(' '.join(dev))),vals

def editorial(blocked,out):
    import html
    counts=Counter(); sets=defaultdict(list);seen=set()
    for p in sorted(Path('makh/text').glob('*.xml')):
        try:
            tree=ET.parse(p)
        except ET.ParseError:counts['malformed_xml']+=1;continue
        split=int(digest(p.name)[:8],16)%10
        name='realtest' if split==0 else 'realdev' if split==1 else 'realtrain'
        counts[name+'_docs']+=1
        for el in tree.iter('p'):
            para=''.join(el.itertext())
            if not any(c in para for c in VOW+SH):continue
            for s in sentences(' '.join(para.split())):
                if len(s)<14 or len(s)>750 or not any(x in s for x in VOW+SH):continue
                if not re.search('[ٹپچڈڑگںھےیکہ]',s):continue
                if sum(c in VOW+SH for c in s)>0.18*len(s):continue
                v=canonical(s)
                if not v or digest(v) in seen or blocked.intersection(grams(s)):continue
                seen.add(digest(v))
                if not any(a in VOW for a in s) and SH not in s:continue
                sets[name].append((p.name,s))
    held=set(g for k in ('realtest','realdev') for _,s in sets[k] for g in grams(s))
    sets['realtrain']=[(p,s) for p,s in sets['realtrain'] if not held.intersection(grams(s))]
    for k in ('realtest','realdev','realtrain'):
        rows=sets[k]
        write(k,[s for p,s in rows])
        write(k+'_docs',[p for p,s in rows])
        counts[k+'_size']=len(rows)
        counts[k+'_marked']=sum(c in VOW+SH for p,s in rows for c in s)
        counts[k+'_used_docs']=len(set(p for p,s in rows))
    out.update(counts)
    Path('data/profile.json').write_text(json.dumps(out,indent=2))
    print(out,flush=True)
if __name__=='__main__':
    editorial(*primary())
