from pathlib import Path
import sys,shutil,json
from safetensors.torch import load_file
from net import *
from zabar.marks import features
def convert(root='run',out='model'):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    model=Tagger()
    model.load_state_dict(load_file(root/'weights.safetensors'))
    model.eval()
    torch.onnx.export(model,(torch.ones((1,119,3),dtype=torch.long),),str(out/'zabar.onnx'),opset_version=17,input_names=['features'],output_names=['logits'],dynamic_axes={'features':{0:'batch',1:'length'},'logits':{0:'batch',1:'length'}},dynamo=False)
    shutil.copyfile('data/priors.json',out/'priors.json')
    for f in ['weights.safetensors','history.jsonl','selection.json']:shutil.copyfile(root/f,out/f)
    from zabar import Zabar
    import numpy as np
    demo='آج ہم اردو زبان میں لکھی ہوئی ایک کتاب پڑھ رہے ہیں۔'
    xx=features(demo)
    with torch.no_grad():p=model(torch.from_numpy(xx[None]))[0].numpy()
    net=Zabar(out)
    y=net.logits(demo)
    print('ONNX maximum absolute logit difference',abs(y-p).max())
    assert np.allclose(p,y,rtol=2e-4,atol=4e-5)
    for s in (demo,'پاکستان میں تعلیم اور تحقیق کے نئے مواقع پیدا ہو رہے ہیں۔','ایک خوبصورت صبح علی سکول گیا۔ اس نے کہا کہ مجھے اردو بہت پسند ہے۔','یہ شہر بہت بڑا ہے اور یہاں کئی اچھے لوگ رہتے ہیں۔'):
        print(net(s,'reading'))
if __name__=='__main__':convert(*sys.argv[1:])
