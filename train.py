"""Train a from-scratch CNN on object/background crops from COCO annotations."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import random_split, DataLoader
from torch.utils.tensorboard import SummaryWriter
from dataset import CocoBinaryCropDataset

class ConvBlock(nn.Module):
    def __init__(self,cin,cout):
        super().__init__(); self.block=nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(inplace=True),nn.MaxPool2d(2))
    def forward(self,x): return self.block(x)

class SmallCNN(nn.Module):
    """Four convolutional stages; global average pooling limits parameter count."""
    def __init__(self,num_classes=2):
        super().__init__(); self.features=nn.Sequential(ConvBlock(3,32),ConvBlock(32,64),ConvBlock(64,128),ConvBlock(128,192))
        self.pool=nn.AdaptiveAvgPool2d(1); self.classifier=nn.Sequential(nn.Flatten(),nn.Dropout(.25),nn.Linear(192,num_classes))
    def forward(self,x): return self.classifier(self.pool(self.features(x)))

class EarlyStopping:
    def __init__(self,patience=4,min_delta=1e-4): self.patience=patience; self.min_delta=min_delta; self.best=float("inf"); self.bad=0
    def step(self,value):
        if value < self.best-self.min_delta: self.best=value; self.bad=0; return False
        self.bad+=1; return self.bad>=self.patience

def run(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ds=CocoBinaryCropDataset(args.annotations,args.images,image_size=128,augment=True)
    if len(ds)<4: raise RuntimeError("Not enough annotated crops. Need valid COCO boxes first.")
    nval=max(1,int(.2*len(ds))); ntrain=len(ds)-nval
    train_ds,val_ds=random_split(ds,[ntrain,nval],generator=torch.Generator().manual_seed(args.seed))
    train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=0)
    val_loader=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=0)
    model=SmallCNN().to(device); criterion=nn.CrossEntropyLoss(); optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",factor=.5,patience=2)
    writer=SummaryWriter(args.log_dir); stopper=EarlyStopping(args.patience); best=1e9
    Path(args.output).parent.mkdir(parents=True,exist_ok=True); history=[]
    for epoch in range(args.epochs):
        model.train(); train_loss=0; correct=total=0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device); optimizer.zero_grad(set_to_none=True); logits=model(x); loss=criterion(logits,y); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            train_loss+=loss.item()*len(y); correct+=(logits.argmax(1)==y).sum().item(); total+=len(y)
        train_loss/=max(total,1); train_acc=correct/max(total,1)
        model.eval(); val_loss=0; vcorrect=vtotal=0
        with torch.no_grad():
            for x,y in val_loader:
                x,y=x.to(device),y.to(device); logits=model(x); val_loss+=criterion(logits,y).item()*len(y); vcorrect+=(logits.argmax(1)==y).sum().item(); vtotal+=len(y)
        val_loss/=max(vtotal,1); val_acc=vcorrect/max(vtotal,1); scheduler.step(val_loss)
        writer.add_scalar("loss/train",train_loss,epoch); writer.add_scalar("loss/validation",val_loss,epoch)
        writer.add_scalar("accuracy/train",train_acc,epoch); writer.add_scalar("accuracy/validation",val_acc,epoch)
        row={"epoch":epoch+1,"train_loss":train_loss,"val_loss":val_loss,"train_accuracy":train_acc,"val_accuracy":val_acc,"lr":optimizer.param_groups[0]["lr"]}; history.append(row)
        print(row)
        if val_loss<best:
            best=val_loss; torch.save({"model_state_dict":model.state_dict(),"classes":["background","robotic_arm"],"epoch":epoch+1},args.output)
        if stopper.step(val_loss): print("Early stopping triggered"); break
    writer.close(); Path(args.metrics).parent.mkdir(parents=True,exist_ok=True); Path(args.metrics).write_text(json.dumps(history,indent=2))
    print(f"Best checkpoint: {args.output}; metrics: {args.metrics}; device: {device}")

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--annotations",default="annotations/instances.json"); p.add_argument("--images",default="data/images")
    p.add_argument("--epochs",type=int,default=8); p.add_argument("--batch-size",type=int,default=8); p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--patience",type=int,default=4); p.add_argument("--seed",type=int,default=42); p.add_argument("--cpu",action="store_true")
    p.add_argument("--output",default="runs/best_model.pt"); p.add_argument("--metrics",default="runs/metrics.json"); p.add_argument("--log-dir",default="runs/tensorboard")
    run(p.parse_args())
