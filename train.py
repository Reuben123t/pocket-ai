import argparse, os
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

class DigitNet(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Flatten(),nn.Linear(784,256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,10))
    def forward(self,x): return self.net(x)

def main():
    p=argparse.ArgumentParser(description="Train handwritten digit classifier"); p.add_argument("--epochs",type=int,default=5); p.add_argument("--batch-size",type=int,default=128); p.add_argument("--data-dir",default="data"); p.add_argument("--out",default="digit_model.pt"); a=p.parse_args()
    d=torch.device("cuda" if torch.cuda.is_available() else "cpu"); print(f"Training on {d}"+(f" ({torch.cuda.get_device_name(0)})" if d.type=="cuda" else " — enable Colab T4 GPU for acceleration"))
    tf=transforms.ToTensor(); ds=datasets.MNIST(a.data_dir,train=True,download=True,transform=tf); test=datasets.MNIST(a.data_dir,train=False,download=True,transform=tf); n=int(.9*len(ds)); tr,va=random_split(ds,[n,len(ds)-n],generator=torch.Generator().manual_seed(42))
    tl=DataLoader(tr,batch_size=a.batch_size,shuffle=True,num_workers=2,pin_memory=d.type=="cuda"); vl=DataLoader(va,batch_size=256,num_workers=2,pin_memory=d.type=="cuda")
    m=DigitNet().to(d); opt=torch.optim.AdamW(m.parameters(),lr=1e-3); lossfn=nn.CrossEntropyLoss()
    for ep in range(1,a.epochs+1):
        m.train(); total=correct=seen=0
        for x,y in tl:
            x,y=x.to(d),y.to(d); opt.zero_grad(); z=m(x); loss=lossfn(z,y); loss.backward(); opt.step(); total+=loss.item()*len(y); correct+=(z.argmax(1)==y).sum().item(); seen+=len(y)
        m.eval(); vc=vn=0
        with torch.no_grad():
            for x,y in vl:
                x,y=x.to(d),y.to(d); vc+=(m(x).argmax(1)==y).sum().item(); vn+=len(y)
        print(f"Epoch {ep:02}/{a.epochs} | train loss {total/seen:.4f} | train acc {correct/seen:.1%} | val acc {vc/vn:.1%}")
    os.makedirs(os.path.dirname(a.out) or ".",exist_ok=True); torch.save({"state_dict":m.cpu().state_dict(),"architecture":"DigitNet","classes":10},a.out); print(f"Saved checkpoint: {a.out}")
    m.to(d).eval(); loader=DataLoader(test,batch_size=512); c=n=0
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(d),y.to(d); c+=(m(x).argmax(1)==y).sum().item(); n+=len(y)
    print(f"Test accuracy: {c/n:.2%}")
if __name__=="__main__": main()
