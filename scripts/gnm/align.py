"""(our python) align.py NAME : one similarity laying the GNM head into our own space (mm), solved over all pictures with our cameras; says how far GNM's and our cameras disagree (good: rms below 8 px of 1080) -> NAME/gnm/al.npz"""
import sys; from g import *; from scipy.optimize import least_squares
z=np.load(GD+'mesh.npz'); gn=list(z['gn']); G=z['groups']
b=z['neutral']; sk=G[gn.index('skin_exterior')]>.5; top=b[:,1]; e=b[G[gn.index('left_eye')]>.5].mean(0); f=np.where(sk&(b[:,2]>e[2]-.035)&(abs(b[:,1]-e[1]+.03)<.085))[0][::7]; print('points',len(f),'eye',e)
F=z['frames']; n=len(F)
def X(q,k): return (Ro.from_rotvec(q[3:6]).apply(z['bind'][k][f]-e*[0,1,1]))*q[6]*1000+q[:3]+[0,1549.48,0]
def r(q): return np.concatenate([(project(X(q,k),C['h%03d'%F[k]])[:,:2]-z['v2'][k][f]).ravel() for k in range(n)])
o=least_squares(r,[0,0,70,0,0,0,1.],loss='soft_l1',f_scale=6); q=o.x; print('shift',q[:3].round(1),'turn',np.degrees(q[3:6]).round(2),'scale',q[6].round(4))
for k in range(n): d=project(X(q,k),C['h%03d'%F[k]])[:,:2]-z['v2'][k][f]; l=z['lm_coordinates'][k]-z['lm2'][k]; print('picture',F[k],'yaw',round(np.degrees(C['h%03d'%F[k]]['yaw'])),'cameras differ px mean %s rms %.1f'%(d.mean(0).round(1),np.sqrt((d**2).sum(1).mean())),'| landmarks fit rms %.1f px median %.1f'%(np.sqrt((l**2).sum(1).mean()),np.median(np.linalg.norm(l,axis=1))))
np.savez(GD+'al.npz',q=q,e=e)
