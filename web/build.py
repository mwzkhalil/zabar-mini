"""Embed the trained model, word statistics and freestanding WebAssembly in one local file."""
import base64,json,sys,pathlib
import numpy as np
from safetensors.numpy import load_file
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from zabar.marks import *
root=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'model')
web=pathlib.Path(__file__).resolve().parent
sd=load_file(root/'weights.safetensors')
ar=[]
def add(x):
    ar.append(x.astype('<f4').ravel())
def bn(p):
    sc=sd[p+'.weight']/np.sqrt(sd[p+'.running_var']+1.e-5)
    add(sc);add(sd[p+'.bias']-sc*sd[p+'.running_mean'])
def conv(p):
    add(sd[p+'.weight'].transpose(2,1,0))
    if p+'.bias' in sd:add(sd[p+'.bias'])
for s in ('char','left','right'):add(sd[s+'.weight'])
for i in range(6):
    p=f'layers.{i}.fn.'
    bn(p+'0');conv(p+'1');bn(p+'2');conv(p+'5')
bn('tail.0');conv('tail.1');conv('tail.4')
arr=np.concatenate(ar)
def b64(b):return base64.b64encode(b).decode()
model=dict(w=b64(arr.tobytes()),wasm=b64((web/'zabar.wasm').read_bytes()),prior=json.loads((root/'priors.json').read_text(encoding='utf8')),table=TABLE,chars=VOCAB,ur=''.join(chr(i) for i in range(0x600,0x900) if ur(chr(i))),map={chr(k):v for k,v in MAP.items()},stops=STOPS,target=TARGET,vow=VOW,sh=SH,vocab=max(VOCAB.values())+1)
s=(web/'app.html').read_text(encoding='utf8').replace('/*KERNEL*/',(web/'worker.js').read_text(encoding='utf8')).replace('/*MODEL*/',json.dumps(model,ensure_ascii=False,separators=(',',':')))
pathlib.Path(sys.argv[2] if len(sys.argv)>2 else 'Zabar_Mini.html').write_text(s,encoding='utf8')
print('Packed',len(arr),'floats, HTML',len(s.encode()),'bytes')
