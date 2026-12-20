import cv2, numpy as np, sys, os
from PIL import Image
M='/home/claude/mode-magazine/images/'
src={
 'v-onharu':'/home/claude/onharu/images/CL06.jpg',
 'v-mode':M+'cover-2027-05-bg.webp',
 'v-maru':'/home/claude/maru-air/images/magazine/MG-04.webp',
 'g-onharu':'/home/claude/onharu/images/CL01.jpg',
 'g-mode':M+'cover-2027-04-bg.webp',
 'g-maru':'/home/claude/maru-air/images/company/CO-04.webp',
 'h-2026':'/home/claude/onharu/images/CR01.jpg',
 'h-2025':M+'cast/CA01.webp',
 'h-2024':'/home/claude/maru-air/images/careers/culture/CC-08.webp',
 'h-next':'/home/claude/maru-air/images/careers/culture/CC-10.webp',
 'wide':'/home/claude/maru-air/images/careers/culture/CC-05.webp',
}
def load(p,k):
    im=Image.open(p).convert('RGB'); w=2200 if k=='wide' else 1100
    if im.width>w: im=im.resize((w,int(im.height*w/im.width)),Image.LANCZOS)
    return cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR)
imgs={k:load(p,k) for k,p in src.items()}
labs={k:cv2.cvtColor(v,cv2.COLOR_BGR2LAB).astype(np.float32) for k,v in imgs.items()}
stats={k:(l.reshape(-1,3).mean(0),l.reshape(-1,3).std(0)) for k,l in labs.items()}
avgm=np.mean([s[0] for s in stats.values()],0); avgs=np.mean([s[1] for s in stats.values()],0)
# 목표 톤: 밝고 부드러운 웜 뉴트럴, 채도 살짝 낮춤
tm=np.array([max(avgm[0],150.0),129.0,131.8]); ts=np.array([avgs[0]*0.92, avgs[1]*0.80, avgs[2]*0.80])
# 공통 커브: 검정 살짝 띄우고 하이라이트 부드럽게
x=np.arange(256)/255.0
curve=0.035+0.93*(x+0.10*np.sin(np.pi*x)*(0.5-x)*-1)
lut=np.clip(curve*255,0,255).astype(np.uint8)
out=sys.argv[1]; os.makedirs(out,exist_ok=True)
for k,l in labs.items():
    m,s=stats[k]; t=(l-m)/(s+1e-6)*ts+tm
    t=0.7*t+0.3*l
    bgr=cv2.cvtColor(np.clip(t,0,255).astype(np.uint8),cv2.COLOR_LAB2BGR)
    bgr=cv2.LUT(bgr,lut)
    Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).save(f'{out}/{k}.webp','WEBP',quality=80)
    print(k, np.round(m,1))
