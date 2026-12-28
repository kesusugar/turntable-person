"""python profile_over.py NAME OUT pictures : the matte's contour of the video (red) and the model's silhouette of the bare skin (green), forehead to throat, 2x"""
import sys,json,numpy as np,cv2; from ras import *; from person import get
d,S=get(sys.argv[1]); C=json.load(open(d+'/cams.json')); cap=cv2.VideoCapture(S['face']); al=np.load(d+'/head/alpha.npy',mmap_mode='r'); o=[]
Q=[]; n0=0; T=[]
for n in ('Face_Portrait','Skin_Neck'): z=np.load(d+'/m/parts/%s.npz'%n); Q.append(z['P']*1000.); T.append(z['T'].astype(np.int64)+n0); n0+=len(z['P'])
Q,T=np.concatenate(Q),np.concatenate(T)
for k in [int(a) for a in sys.argv[3].split(',')]:
    c=C['h%03d'%k]; c['at']=np.array(c['at']); cap.set(cv2.CAP_PROP_POS_FRAMES,k); v=cap.read()[1]; p=project(np.array([[0,1549.48-35,95.]]),c)[0]; f=2.; M=np.float32([[f,0,330-p[0]*f],[0,f,420-p[1]*f]]); v=cv2.warpAffine(v,M,(760,900),flags=cv2.INTER_CUBIC)
    a=al[k//3].astype(np.float32); a=cv2.warpAffine(a,np.float32([[f*1.5,0,330-p[0]*f],[0,f*1.5,420-p[1]*f]]),(760,900),flags=cv2.INTER_CUBIC)
    c2=dict(c,tx=(c['tx']-p[0])*f+330,ty=(c['ty']-p[1])*f+420,s=c['s']*f); I,_,_=raster(project(Q,c2),T,900,760,False)
    for m,col in ((np.uint8(a>127),(0,0,255)),(np.uint8(I>=0),(0,220,0))): cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(v,cs,-1,col,1,cv2.LINE_AA)
    cv2.putText(v,'%d yaw %.0f'%(k,np.degrees(c['yaw'])),(8,890),0,.8,(255,255,255),2); o.append(v)
cv2.imwrite(sys.argv[2],np.hstack(o))
