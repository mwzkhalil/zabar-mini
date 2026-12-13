"""Zabar Mini. Offline Urdu diacritization with bounded convolutional context."""
import argparse, json, re, os
from pathlib import Path
import numpy as np
from .ez import prob
from .marks import TABLE,SH,VOW,TARGET,MAP,parse,features,key,spans,ur,bare,tag
REPO='mahwizzzz/Zabar-Mini'

def model_dir(model=None):
    """Use a local folder if given, otherwise download the files from Hugging Face."""
    model=model or os.environ.get('ZABAR_MODEL')
    if model:return Path(model)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(REPO,allow_patterns=['zabar.onnx','priors.json']))

HALO=56
WIDTH=1024
MODES=('soft','full','reading','careful','vowels','prose')
def scores(logits,text,p,mode='full',dense_w=1.0,sparse_w=1.0):
    if mode not in MODES:raise ValueError(mode)
    z=logits[:,:12].copy()
    if mode=='prose':
        boost=np.clip(logits[:,12:15]-logits[:,12:].mean(1,keepdims=True),-3.,3.)
        z[:,1:4]+=boost
        z[:,6:9]+=boost
        return z
    if p:
        words=list(spans(text))
        pairs=set(p.get('pairs',[]))
        terms=[text[a:b].translate(MAP) for a,b in words]
        for wi,(i,j) in enumerate(words):
            word=text[i:j];k=key(word)
            stat=p['dense'].get(k)
            if mode=='soft' and stat and j-i==len(stat[0]):
                a=dense_w*(1.6 if stat[1]<5 else 2.3)
                for u,b in enumerate(stat[0]):z[i+u,b]+=a
            if mode in ('full','careful','reading','vowels'):
                use_reader=mode in ('reading','vowels')
                for pattern,probability in p.get('empirical',{}).get(k,[]):
                    if j-i!=len(pattern):continue
                    for u,b in enumerate(pattern):z[i+u,b]+=probability*(4.0 if use_reader else 10.0)
                variants=p.get('candidates',{}).get(k)
                if variants and j-i==len(variants[0]):
                    winner=max(variants,key=lambda ts:sum(float(z[i+u,t]) for u,t in enumerate(ts)))
                    for u,b in enumerate(winner):z[i+u,b]+=5.
            if mode in ('reading','vowels'):
                after=words[wi+1] if wi+1<len(words) else None
                ez=bool(after and len(word)>1 and text[j:after[0]]==' ' and (key(text[i:after[1]]) in pairs or ('ez' in p and prob(terms,wi,p['ez'])>=0)))
                for u,b,n,rate in p['sparse'].get(k,[]):
                    if i+u>=j:continue
                    if u==len(word)-1 and b==2 and not ez:continue
                    a=(3.5 if rate>=.48 else 2.1 if rate>=.14 else .8)*sparse_w
                    if b in (1,2,3):a+=float(logits[i+u,12:15].argmax()==b-1)*.55
                    if b==5 and z[i+u,1:4].max()>z[i+u,0] and z[i+u,1:4].max()>z[i+u,4]:
                        c=6+int(z[i+u,1:4].argmax())
                        z[i+u,c]=max(z[i+u,c],z[i+u,c-5]+a-1.8)
                    z[i+u,b]+=a
                standard=p.get('words',{}).get(word)
                if standard:
                    for u,b in enumerate(standard):
                        if not (ez and u==len(word)-1):z[i+u,b]=max(z[i+u])+8.
                if ez and word[-1] not in 'یئےہواں':z[j-1,2]=max(z[j-1])+5.
                elif len(word)>1 and word[-1] not in 'اآیہوےں':
                    z[j-1,2]-=10.
                    z[j-1,1]-=3.
                    z[j-1,3]-=3.
    return z

def render(text,existing,logits,p,mode='full',threshold=None):
    z=scores(logits,text,p,mode)
    out=[]
    pred=z.argmax(-1)
    if threshold is None:threshold={'soft':0,'full':0,'reading':.54,'careful':.90,'vowels':.55,'prose':0}[mode]
    if not 0<=threshold<=1:raise ValueError('threshold must lie in 0..1')
    conf=1/np.exp(z-z.max(1,keepdims=True)).sum(1)
    for i,c in enumerate(text):
        out.append(c)
        if existing[i]:
            out.append(existing[i]);continue
        if not ur(c) or conf[i]<threshold:continue
        b=TABLE[int(pred[i])]
        if mode in ('reading','vowels'):
            if b=='ْ' and (i+1>=len(text) or not ur(text[i+1]) or c in 'ویاےںھ'):continue
            if c in 'آںےھؤئ' and b in ('َ','ِ','ُ','ْ'):continue
            if c=='ا' and i and ur(text[i-1]) and b in VOW:continue
            if c in 'یےوا' and b in VOW and i+1<len(text) and ur(text[i+1])==False:continue
            if mode=='vowels':b=''.join(c for c in b if c in VOW)
        out.append(b)
    return ''.join(out)

class Zabar:
    def __init__(self,model=None,threads=2):
        import onnxruntime as ort
        root=model_dir(model)
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=threads;opt.inter_op_num_threads=1
        self.ort=ort.InferenceSession(str(root/'zabar.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
        self.priors=json.loads((root/'priors.json').read_text(encoding='utf8'))
    def forward(self,x):
        return self.ort.run(None,{'features':x})[0]
    def logits(self,text):
        x=features(text)
        return self.forward(x[None])[0]
    def __call__(self,s,mode='full',confidence=None,block=WIDTH,segment=True):
        if mode not in MODES:raise ValueError(mode)
        if block<1:raise ValueError('Block size must be positive')
        if not segment:return self._unit(s,mode,confidence,block)
        # Preserve each separator verbatim. Never allow padding for the preceding sentence to enter a new one.
        parts=re.split(r'((?<=[۔؟!])\s+|[\r\n]\s*)',s)
        return ''.join(w if i%2 or not w else self._unit(w,mode,confidence,block) for i,w in enumerate(parts))
    def _unit(self,s,mode,confidence,block):
        if block<1:raise ValueError('Block size must be positive')
        if not s:return s
        text,old=parse(s)
        if not text:return s
        # Calculate word offsets on the full string. The 56-character halo supplies exact CNN context.
        x=features(text)
        logits=np.empty((len(text),16),np.float32)
        for a in range(0,len(text),block):
            b=min(a+block,len(text));lo=max(0,a-HALO);hi=min(len(text),b+HALO)
            logits[a:b]=self.forward(x[None,lo:hi])[0,a-lo:b-lo]
        out=render(text,old,logits,self.priors,mode,confidence)
        if bare(out)!=bare(s):raise AssertionError('Base text changed')
        return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    src=parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--text');src.add_argument('--input',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--mode',choices=MODES,default='full')
    parser.add_argument('--confidence',type=float);parser.add_argument('--model',type=Path)
    parser.add_argument('--threads',type=int,default=2)
    a=parser.parse_args()
    model=Zabar(a.model,a.threads)
    if a.output:
        with a.output.open('x',encoding='utf8',newline='') as dst:
            if a.input:
                with a.input.open(encoding='utf8',newline='') as src:
                    dst.write(model(src.read(),a.mode,a.confidence))
            else:dst.write(model(a.text,a.mode,a.confidence))
    else:
        import sys
        if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf8',newline='')
        if a.input:
            with a.input.open(encoding='utf8',newline='') as src:
                sys.stdout.write(model(src.read(),a.mode,a.confidence))
        else:print(model(a.text,a.mode,a.confidence))
if __name__=='__main__':main()
