from cams import *; import json
Z=dict(unit=1.01353,floor=-812.28); H=Cam(); V=cv2.VideoCapture(json.load(open('../../example_woman_body/person.json'))['face']); K=2.0
def mm2(i,x,y):  # body mm (at the axis plane) -> 720x960 crop px
    f=H.fr[i]; D=H.fl/(H.pm*np.exp(f[5])); return f[3]+H.fl*(x/Z['unit']/1000)/D, f[4]-H.fl*((y/Z['unit']+Z['floor'])/1000)/D
out=[]
for a in (0,91,180):
    i=H.at(a); V.set(1,int(H.k[i])*3); im=V.read()[1]; al=H.al(i,3); M=1.5; S=np.float32([[1/.55,0,0],[0,1/.55,0]])
    # crop: x -330..330, y 0..1600 at 1.0 px/mm -> cut 700..1400 and 0..800
    x0,y1=mm2(i,-330,1600); x1,y0=mm2(i,330,0); q=np.float32([[x0+110,y1],[x1+110,y1],[x0+110,y0]])*1.5; T=cv2.getAffineTransform(q,np.float32([[0,0],[660,0],[0,1600]])); g=cv2.warpAffine(im,T,(660,1600),flags=cv2.INTER_CUBIC)
    for y in range(0,1600,50): cv2.line(g,(0,1600-y),(12 if y%100 else 660,1600-y),(0,0,255) if y%100==0 else (0,200,0),1); cv2.putText(g,str(y),(2,1597-y),0,.4,(0,0,255),1) if y%100==0 else 0
    for x in range(-300,301,100): cv2.line(g,(330+x,0),(330+x,1600),(255,120,0),1)
    cv2.imwrite('r%d.png'%a,g); out.append(g)
    r=[]
    for y in range(20,1420,40):
        u,v=mm2(i,0,y); row=al[int(round(v))]; e=np.flatnonzero(np.diff(np.r_[0,row,0])); D=H.fl/(H.pm*np.exp(H.fr[i][5])); s=[tuple(int(round((c-H.fr[i][3])*D/H.fl*1000*Z['unit'])) for c in e[k:k+2]) for k in range(0,len(e),2)]; r.append('%d:%s'%(y,' '.join('%d..%d'%c for c in s if c[1]-c[0]>8)))
    print(a,' | '.join(r))
A=np.hstack(out); cv2.imwrite('x.jpg',np.vstack([A[180:900],A[900:]])[:, :],[1,88])
