"""Reversible tagging of the original text. The user string is never normalized."""
from functools import lru_cache
import hashlib, re, unicodedata as ud
from collections import Counter
import numpy as np

VOW='َُِ'
CORE=VOW+'ْ'
SH='ّ'
TAN='ًٌٍ'
TARGET=CORE+SH+TAN
TABLE=['',*CORE,SH,*(SH+c for c in VOW),*TAN]
LABEL={v:i for i,v in enumerate(TABLE)}
ALPHA='ءآأؤإئابةتثجحخدذرزسشصضطظعغفقلمنهوىيپچژکگںھہیےٹڈڑۃۂۀۓ۞ڤڨڎڂڏڙڳڻڀٺڌڇٻڄښګےکۍېٹٹقئ'
ALPHA=''.join(dict.fromkeys(ALPHA))
VOCAB={c:i+6 for i,c in enumerate(ALPHA)}
MAP=str.maketrans({'ي':'ی','ى':'ی','ك':'ک','ه':'ہ','ې':'ی','ۀ':'ۂ','ھ':'ھ','ہ':'ہ'})
STOPS='۔.!؟?؛:\n'
REMOVE=str.maketrans('','',TARGET)
def bare(s):return s.translate(REMOVE)
def digest(s):return hashlib.sha256(s.encode('utf8')).hexdigest()
@lru_cache(4096)
def ur(c):
    return bool(c and '\u0600'<=c<='\u08ff' and 'ARABIC LETTER' in ud.name(c,'') and ud.category(c).startswith('L'))
def tag(s):
    a=next((c for c in s if c in CORE+TAN),'')
    return LABEL.get((SH if SH in s else '')+a,LABEL.get(a,0))

def parse(s):
    chars=[]; marks=[]
    for c in s:
        if c in TARGET and chars and ur(chars[-1]):
            marks[-1]+=c
        else:
            chars.append(c);marks.append('')
    return ''.join(chars),marks

@lru_cache(4096)
def code(c):
    if ur(c):return VOCAB.get(c.translate(MAP),5)
    return 1 if c in STOPS else 2 if c.isspace() else 3 if c.isdigit() else 4
def features(s):
    u=np.fromiter(map(code,s),dtype=np.int64,count=len(s))
    ix=np.arange(len(s))
    non=u<5
    left=ix-np.maximum.accumulate(np.where(non,ix,-1))
    right=np.minimum.accumulate(np.where(non,ix,len(s))[::-1])[::-1]-ix
    return np.stack([u,np.minimum(7,left),np.minimum(7,right)],axis=1)

def pack(labelled,partial=False):
    text,m=parse(labelled)
    ids=features(text)
    gold=np.array([tag(x) if ur(c) and (not partial or any(z in x for z in VOW+SH)) else -100 for c,x in zip(text,m)],dtype=np.int64)
    return ids,gold

def canonical(s):
    return ' '.join(''.join(c.translate(MAP) if ur(c) else ' ' for c in bare(s)).split())

def tokens(s):
    return [x for x in re.split(r'[\s،۔؟!؛,.:]+',s) if x]

def spans(s):
    i=0
    while i<len(s):
        if ur(s[i]):
            j=i+1
            while j<len(s) and ur(s[j]):j+=1
            yield i,j
            i=j
        else:i+=1

def key(s):
    h=2166136261
    for c in s.translate(MAP):
        h=((h^ord(c))*16777619)&4294967295
    return str(h)
