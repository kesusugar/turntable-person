from cams import *; import json
H=Cam(); Z=json.load(open('seat.json')); K,FL=Z['unit'],Z['floor']; b=np.load('body.npz'); P,T=b['P'].astype(float),b['T'].astype(np.int64)
def at(frame):  # row of the solved list for a video frame
    j=[i for i in range(len(H.k)) if (int(H.k[i])%len(H.A))==frame//3]; return j[0]
def spot(i,u,v):
    zb,j,b1,b2=H.z(P/K+[0,FL,0],T,i); u,v=int(u),int(v); 
    if j[v,u]<0: return None
    q=T[j[v,u]]; a,c=b1[v,u],b2[v,u]; return (P[q[0]]*(1-a-c)+P[q[1]]*a+P[q[2]]*c).round().astype(int).tolist()
if __name__=='__main__':
    f,bk,sl,sr=at(0),at(290),at(105),at(475); print([round(H.yaw[i]) for i in (f,bk,sl,sr)])
    L=[('hemL_out',f,390,185),('hemL_in',f,345,208),('hemR_out',f,86,186),('hemR_in',f,138,211),('beltline',f,240,304),('Vbottom',f,240,92),('pipe front',f,190,125),('pipe front R',f,300,125),('pipe side',f,150,132),('flapR tl',f,153,136),('flapR br',f,218,152),('flapL tl',f,268,136),('flapL br',f,334,152),('wristL',f,436,325),('wristR',f,42,322),('neck side shoulder',f,205,62),('elbowL',f,385,235)]
    for n,i,x,y in L: print(n,spot(i,x+10,y+133))
    for n,i,x,y in [('back pipe',bk,720-480,98),('collar back low',bk,715-480,45),('back belt top',bk,715-480,292)]: print(n,spot(i,x+10,y+133))
    for n,i,k,x,y in [('hem trou front L',f,0,200,445),('hem side',sl,1,430,484),('hem r',sr,3,980,480),('cargo flap top f',sr,3,950,128),('flap low',sr,3,948,160),('pocket low',sr,3,945,230),('pocket back',sr,3,1025,150),('cargo sl top',sl,1,360,128),('cargo sl back',sl,1,435,130),('cargo low',sl,1,430,232),('shoe toe',sr,3,1075,505),('waist',f,0,130,20)]: print(n,spot(i,x-280*k+117,y+427))
    Y=P[:,1]
    for y in range(40,1500,80):
        m=abs(Y-y)<4; print(y,'x',P[m,0].min().round(),P[m,0].max().round(),'z',P[m&(abs(P[:,0])<190),2].min().round(),P[m&(abs(P[:,0])<190),2].max().round())
