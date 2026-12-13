import random,json,time,argparse,math,os
from pathlib import Path
import numpy as np
from zabar.marks import *
from net import *
import torch.nn.functional as F
from safetensors.torch import save_file
from data import read
L=112
def sequences(texts,partial=False,seed=73):
    seq=[]
    rnd=random.Random(seed)
    for text in texts:
        x,y=pack(text,partial)
        if partial:
            seen=np.flatnonzero(y!=-100)
            if len(seen)==0:continue
            i=int(rnd.choice(seen))
            start=max(0,min(len(y)-L,i-rnd.randint(26,86)))
            seq.append((x[start:start+L],y[start:start+L]))
        else:
            for i in range(0,len(y),L):
                a=x[i:i+L];b=y[i:i+L]
                if (b>=0).any():seq.append((a,b))
    xb=np.zeros((len(seq),L,3),dtype=np.int64)
    yb=np.full((len(seq),L),-100,dtype=np.int64)
    for i,(a,b) in enumerate(seq):
        xb[i,:len(b)]=a;yb[i,:len(b)]=b
    return torch.from_numpy(xb),torch.from_numpy(yb)

def packed_lex(seed):
    a=read('lex');random.Random(seed).shuffle(a)
    return [' '.join(a[i:i+12]) for i in range(0,len(a),12)]

def getdata(seed):
    items=[sequences(packed_lex(seed)),sequences(read('train')),sequences(read('dev')),sequences(read('realtrain'),True),sequences(read('realdev'),True)]
    print('Data shapes', [list(x.shape) for x,y in items],flush=True)
    return items
def vowel(y):
    return torch.where(y>=6, y-5, y)
@torch.no_grad()
def val(net,data,dev,part=False):
    net.eval()
    x,y=data
    yh=torch.cat([net(b.to(dev)).cpu() for b in x.split(96)])
    if part:
        m=(y>0)&(y<=8)&(y!=4)
        labels=torch.where(y==5,torch.tensor(4),vowel(y))
        return (yh[:,:,12:].argmax(-1)[m]+1==labels[m]).float().mean().item()
    p=yh[:,:,:12].argmax(-1)
    return [(p[m]==y[m]).float().mean().item() for m in [y>=0,y>0]]

def take(data,n,dev):
    a,b=data;i=torch.randint(0,len(b),(n,))
    return a[i].to(dev),b[i].to(dev)
def train(args):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    lex,dense,valid,sparse,svalid=getdata(args.seed)
    out=Path(args.out);out.mkdir(exist_ok=False,parents=True)
    model=Tagger().to(args.device)
    print('parameters',sum(x.numel() for x in model.parameters()),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.012)
    best=-1
    start=time.time()
    for step in range(1,args.steps+1):
        model.train()
        w=(step-1)/args.steps
        lr=.0025*min(1.,step/75)*(.08+.92*(1+math.cos(w*math.pi))/2)
        opt.param_groups[0]['lr']=lr
        nl=32 if w<.48 else 16
        a,b=take(lex,nl,args.device)
        x,y=take(dense,48-nl,args.device)
        sx,sy=take(sparse,16,args.device)
        z=model(torch.cat([a,x,sx]))
        labels=torch.cat([b,y])
        lossd=F.cross_entropy(z[:48,:,:12].reshape(-1,12),labels.reshape(-1))
        validmark=(sy>0)&(sy<=8)&(sy!=4)
        slabel=torch.where(validmark,torch.where(sy==5,torch.tensor(4,device=sy.device),vowel(sy))-1,-100)
        losss=F.cross_entropy(z[48:,:,12:].reshape(-1,4),slabel.reshape(-1))
        # Sparse blanks never act as negative evidence. A supplied vowel can also teach the dense head.
        zsp=z[48:,:,:12]
        slabel2=torch.where((sy>=1)&(sy<=3),sy,-100)
        if (slabel2>=0).any():
            lossaux=F.cross_entropy(zsp.reshape(-1,12),slabel2.reshape(-1))
        else:lossaux=0.
        loss=lossd+.13*losss+.10*lossaux
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        if step==10 or step%100==0 or step==args.steps:
            d,m=val(model,valid,args.device)
            v=val(model,svalid,args.device,True)
            metric=.45*d+.35*m+.2*v
            stat=dict(step=step,seconds=round(time.time()-start,1),loss=float(loss.detach()),dev_acc=d,dev_marked=m,aux_acc=v,selection=metric,lr=lr)
            print(json.dumps(stat),flush=True)
            with open(out/'history.jsonl','a') as f:print(json.dumps(stat),file=f)
            if metric>best:
                best=metric
                save_file({k:t.detach().cpu().contiguous() for k,t in model.state_dict().items()},out/'weights.safetensors')
                (out/'selection.json').write_text(json.dumps(dict(metrics=stat,args=vars(args),parameters=sum(x.numel() for x in model.parameters())),indent=2))
    print('Training complete',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--steps',default=3200,type=int);p.add_argument('--threads',default=4,type=int)
    p.add_argument('--out',default='run');p.add_argument('--seed',default=73,type=int)
    train(p.parse_args())
