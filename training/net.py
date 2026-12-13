import torch
from torch import nn
from zabar.marks import VOCAB, TABLE
DIL=(1,1,2,4,8,12)
RADIUS=2*sum(DIL)

class Block(nn.Module):
    def __init__(self,width,d):
        super().__init__()
        self.fn=nn.Sequential(nn.BatchNorm1d(width),nn.Conv1d(width,width,5,padding=2*d,dilation=d,bias=False),nn.BatchNorm1d(width),nn.GELU(),nn.Dropout(0.13),nn.Conv1d(width,width,1))
    def forward(self,x):
        return x+self.fn(x)

class Tagger(nn.Module):
    def __init__(self):
        super().__init__()
        self.char=nn.Embedding(max(VOCAB.values())+1,48,padding_idx=0)
        self.left=nn.Embedding(8,8,padding_idx=0)
        self.right=nn.Embedding(8,8,padding_idx=0)
        self.layers=nn.ModuleList(Block(64,d) for d in DIL)
        self.tail=nn.Sequential(nn.BatchNorm1d(64),nn.Conv1d(64,80,1),nn.GELU(),nn.Dropout(.10),nn.Conv1d(80,len(TABLE)+4,1))
    def forward(self,inp):
        c=inp[:,:,0]
        mask=(c!=0).float().unsqueeze(1)
        h=torch.cat((self.char(c),self.left(inp[:,:,1]),self.right(inp[:,:,2])),-1).transpose(1,2)
        for f in self.layers:h=f(h)*mask
        return self.tail(h).transpose(1,2)
