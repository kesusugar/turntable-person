"""python zoomgrid.py NAME ROW OUT x0 y0 x1 y1 scale step : a cut of picture ROW (0 = first kept; numbers are the 720 picture's) taken from the video's full size, ruled"""
import sys,cv2,numpy as np; from person import get
d,S=get(sys.argv[1]); r=int(sys.argv[2]); x0,y0,x1,y1=map(int,sys.argv[4:8]); s=float(sys.argv[8]); st=int(sys.argv[9])
c=cv2.VideoCapture(S['face']); c.set(cv2.CAP_PROP_POS_FRAMES,r*3); im=c.read()[1]; f=im.shape[1]/720; M=np.float32([[f/s,0,x0*f],[0,f/s,y0*f]]); W,H=int((x1-x0)*s),int((y1-y0)*s); a=cv2.warpAffine(im,M,(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
o=a.copy()
for x in range(x0-x0%st+st,x1,st): p=int((x-x0)*s); cv2.line(o,(p,0),(p,H),(255,255,0) if x%(st*5) else (0,0,255),1); x%(st*5) or cv2.putText(o,str(x),(p+2,12),0,.45,(0,0,255),1)
for y in range(y0-y0%st+st,y1,st): p=int((y-y0)*s); cv2.line(o,(0,p),(W,p),(255,255,0) if y%(st*5) else (0,0,255),1); y%(st*5) or cv2.putText(o,str(y),(2,p-2),0,.45,(0,0,255),1)
cv2.imwrite(sys.argv[3],cv2.addWeighted(o,.45,a,.55,0))
