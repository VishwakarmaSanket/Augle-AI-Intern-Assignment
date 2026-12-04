"""COCO-backed PyTorch dataset plus geometry-safe OpenCV transforms."""
from __future__ import annotations
import json, random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def affine_image_and_boxes(image: np.ndarray, boxes: list[list[float]], angle: float=8.0,
                           translate: float=.04, scale_range: tuple[float,float]=(.95,1.05)):
    """Apply one affine transform and transform COCO xywh boxes consistently."""
    h,w=image.shape[:2]; scale=random.uniform(*scale_range); theta=random.uniform(-angle,angle)
    tx=random.uniform(-translate,translate)*w; ty=random.uniform(-translate,translate)*h
    M=cv2.getRotationMatrix2D((w/2,h/2),theta,scale); M[0,2]+=tx; M[1,2]+=ty
    out=cv2.warpAffine(image,M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    transformed=[]
    for x,y,bw,bh in boxes:
        corners=np.array([[x,y,1],[x+bw,y,1],[x,y+bh,1],[x+bw,y+bh,1]],dtype=np.float32)
        pts=corners@M.T; x1=max(0,float(pts[:,0].min())); y1=max(0,float(pts[:,1].min()))
        x2=min(w,float(pts[:,0].max())); y2=min(h,float(pts[:,1].max()))
        if x2>x1 and y2>y1: transformed.append([x1,y1,x2-x1,y2-y1])
    return out, transformed


class CocoBinaryCropDataset(Dataset):
    """Positive object crops vs random background crops derived from COCO boxes."""
    def __init__(self, annotation_file: str, image_root: str, image_size: int=128,
                 augment: bool=True, negatives_per_image: int=1):
        self.root=Path(image_root); self.size=image_size; self.augment=augment
        coco=json.loads(Path(annotation_file).read_text(encoding="utf-8"))
        self.images={im["id"]:im for im in coco["images"]}
        self.anns={i:[] for i in self.images}
        for ann in coco["annotations"]: self.anns.setdefault(ann["image_id"],[]).append(ann["bbox"])
        self.samples=[]
        for image_id,im in self.images.items():
            for box in self.anns.get(image_id,[]): self.samples.append((im["file_name"],box,1))
            for _ in range(negatives_per_image): self.samples.append((im["file_name"],None,0))
        if not self.samples: raise ValueError("No samples. Generate COCO annotations first.")

    def __len__(self): return len(self.samples)

    def __getitem__(self,index):
        filename,box,label=self.samples[index]
        image=cv2.imread(str(self.root/filename))
        if image is None: raise FileNotFoundError(self.root/filename)
        h,w=image.shape[:2]
        if box is not None:
            x,y,bw,bh=box; pad=.12*max(bw,bh)
            x1=max(0,int(x-pad)); y1=max(0,int(y-pad)); x2=min(w,int(x+bw+pad)); y2=min(h,int(y+bh+pad))
        else:
            cw,ch=max(32,w//3),max(32,h//3); x1=random.randint(0,max(0,w-cw)); y1=random.randint(0,max(0,h-ch)); x2=min(w,x1+cw); y2=min(h,y1+ch)
        crop=image[y1:y2,x1:x2]
        if crop.size==0: crop=image
        if self.augment:
            if random.random()<.5: crop=cv2.flip(crop,1)
            if random.random()<.35:
                angle=random.uniform(-8,8); M=cv2.getRotationMatrix2D((crop.shape[1]/2,crop.shape[0]/2),angle,1)
                crop=cv2.warpAffine(crop,M,(crop.shape[1],crop.shape[0]),borderMode=cv2.BORDER_REFLECT_101)
        crop=cv2.resize(crop,(self.size,self.size),interpolation=cv2.INTER_AREA)
        crop=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
        crop=(crop-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        tensor=torch.from_numpy(crop.transpose(2,0,1).copy()).float()
        return tensor,torch.tensor(label,dtype=torch.long)


def make_loader(annotation_file,image_root,batch_size=16,augment=True,shuffle=True):
    ds=CocoBinaryCropDataset(annotation_file,image_root,augment=augment)
    return DataLoader(ds,batch_size=batch_size,shuffle=shuffle,num_workers=0),ds
