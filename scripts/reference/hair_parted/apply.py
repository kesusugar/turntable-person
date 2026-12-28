"""python apply.py WORKDIR : puts the example woman's hair (no fringe, parted), brows into a finished body work folder (after assemble.py and assemble14.py, before export_c.py); about 90 s. Reads WORKDIR/game/{hair,hair_far,clothes,face,face_far}.npz, face.jpg, ../model.json; may be run on the same folder once per assemble."""
import sys,os,json,numpy as np; W=os.path.abspath(sys.argv[1])+'/'; G=W+'game/'; os.chdir(os.path.dirname(os.path.abspath(__file__)))
def strip(d):
    u,T=d['uv'],d['T']; pl=(u[:,1]>.32)&(u[:,0]<.645); fr=(u[:,1]<.2005)&(u[:,1]>.0495)&((abs(u[:,0]-.942)<1e-3)|(abs(u[:,0]-.966)<1e-3)); bad=pl|fr; t=T[~bad[T].any(1)]; k=np.unique(t); re=np.full(len(u),-1); re[k]=np.arange(len(k)); r={a:d[a][k] for a in d if a!='T'}; r['T']=re[t]; return r
for n in ('hair','hair_far'): np.savez(G+n+'.npz',**strip(dict(np.load(G+n+'.npz'))))
import crown,skin15; crown.make('b',G); skin15.fix(G); c=json.load(open(W+'config.json')); c['materials']['fringe']=dict(spec=.05,normal=0,two=True,blend=True,godot=dict(spec=.02,mode='prepass',sharp=True)); c['far']['fringe']=1500; json.dump(c,open(W+'config.json','w'))
