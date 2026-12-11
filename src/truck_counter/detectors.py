from pathlib import Path
import cv2
import numpy as np
from .core import Detection

def nms(detections,threshold=.45):
    kept=[]
    for d in sorted(detections,key=lambda x:x.score,reverse=True):
        from .core import iou
        if all(d.label!=k.label or iou(d.box,k.box)<threshold for k in kept):kept.append(d)
    return kept

class ContourDetector:
    """Experimental carton-colour proposals, NOT a learned box detector."""
    def __init__(self,cfg):self.cfg=cfg
    def detect(self,frame):
        cfg=self.cfg
        x1,y1,x2,y2=cfg['roi']
        crop=frame[y1:y2,x1:x2]
        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
        # Packaging-specific red/brown/yellow foreground; people/background can pass.
        mask=cv2.inRange(hsv,np.array([0,65,45]),np.array([38,255,255]))
        mask |= cv2.inRange(hsv,np.array([165,65,45]),np.array([179,255,255]))
        polygon=np.array(cfg['corridor'],np.int32)-np.array([x1,y1],np.int32)
        valid=np.zeros(mask.shape,np.uint8);cv2.fillPoly(valid,[polygon],255)
        mask &= valid
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        detections=[]
        for c in contours:
            x,y,w,h=cv2.boundingRect(c);area=cv2.contourArea(c)
            if not cfg['min_area'] <= area <= cfg['max_area']:continue
            if not .45 <= w/max(h,1) <= 2.8 or w<10 or h<10:continue
            # Geometric proposal score, not a calibrated detection probability.
            score=min(.95,.3+.6*area/(w*h))
            detections.append(Detection((x+x1,y+y1,x+x1+w,y+y1+h),score))
        return nms(detections)

class TemplateDetector:
    """Same-clip appearance demo. Never use its run as a held-out accuracy test."""
    def __init__(self,image_path,label_path,cfg):
        image=cv2.imread(str(image_path))
        if image is None:raise ValueError('Template image is missing')
        rows=Path(label_path).read_text().splitlines()
        if len(rows)!=1:raise ValueError('Template reference must contain exactly one selected box')
        cls,x,y,w,h=map(float,rows[0].split());ih,iw=image.shape[:2]
        if cls!=0 or min(x-w/2,y-h/2)<0 or max(x+w/2,y+h/2)>1 or min(w,h)<=0:raise ValueError('Invalid reference label')
        crop=image[round((y-h/2)*ih):round((y+h/2)*ih),round((x-w/2)*iw):round((x+w/2)*iw)]
        if min(crop.shape[:2])<8:raise ValueError('Template too small')
        self.reference=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY);self.cfg=cfg
        if self.reference.std()<1:raise ValueError('Template lacks texture')

    def detect(self,frame):
        x0,y0,x1,y1=self.cfg['roi']
        gray=cv2.cvtColor(frame[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
        candidates=[]
        for scale in [.5,.6,.7,.8,.9,1.,1.15,1.3,1.5]:
            h,w=self.reference.shape;w,h=round(w*scale),round(h*scale)
            if min(w,h)<8 or w>=gray.shape[1] or h>=gray.shape[0]:continue
            ref=cv2.resize(self.reference,(w,h))
            scores=cv2.matchTemplate(gray,ref,cv2.TM_CCOEFF_NORMED)
            for _ in range(12):
                _,score,_,point=cv2.minMaxLoc(scores)
                if score<self.cfg.get('template_threshold',.65):break
                x,y=point
                candidates.append(Detection((x+x0,y+y0,x+x0+w,y+y0+h),float(score)))
                scores[max(0,y-h//2):min(scores.shape[0],y+h//2+1),max(0,x-w//2):min(scores.shape[1],x+w//2+1)]=-1
        return nms(candidates,.3)

def letterbox(image,size):
    h,w=image.shape[:2];scale=min(size/w,size/h)
    nw,nh=int(round(w*scale)),int(round(h*scale))
    px,py=(size-nw)//2,(size-nh)//2
    canvas=np.full((size,size,3),114,np.uint8)
    canvas[py:py+nh,px:px+nw]=cv2.resize(image,(nw,nh))
    return canvas,scale,px,py

def decode_yolo11(raw,names,scale,px,py,shape,confidence=.25):
    raw=np.asarray(raw)
    if raw.ndim!=3 or raw.shape[0]!=1 or raw.shape[1]!=4+len(names):
        raise ValueError(f'Expected raw YOLO11 [1,4+classes,N], got {raw.shape}. Export nms=False, batch=1.')
    h,w=shape[:2];result=[]
    for row in raw[0].T:
        if not np.isfinite(row).all():continue
        cls=int(np.argmax(row[4:]));score=float(row[4+cls])
        if score<confidence or names[cls]!='box':continue
        x,y,bw,bh=map(float,row[:4])
        x1=max(0.,(x-bw/2-px)/scale);y1=max(0.,(y-bh/2-py)/scale)
        x2=min(float(w),(x+bw/2-px)/scale);y2=min(float(h),(y+bh/2-py)/scale)
        if x2>x1 and y2>y1:result.append(Detection((x1,y1,x2,y2),score))
    return nms(result)

class OnnxDetector:
    """CPU OpenCV DNN adapter for custom YOLO11 raw detection exports only."""
    def __init__(self,path,metadata):
        import json
        if not Path(path).is_file():raise ValueError('Provide custom box ONNX weights; generic COCO weights are not a box detector.')
        self.meta=json.loads(Path(metadata).read_text(encoding='utf-8'))
        if self.meta.get('architecture')!='yolo11_raw' or 'box' not in self.meta.get('names',[]):
            raise ValueError('Metadata must specify architecture=yolo11_raw and an actual trained box class.')
        self.net=cv2.dnn.readNetFromONNX(str(path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(self,frame):
        size=int(self.meta['input_size']);image,scale,px,py=letterbox(frame,size)
        self.net.setInput(cv2.dnn.blobFromImage(image,1/255.,(size,size),swapRB=True,crop=False))
        return decode_yolo11(self.net.forward(),self.meta['names'],scale,px,py,frame.shape,self.meta.get('confidence',.25))
