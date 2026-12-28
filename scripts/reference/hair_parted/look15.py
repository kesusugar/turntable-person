"""python look15.py OUTPREFIX file,file.. view view.. : pictures in Godot (day light; shade = she faces away from the sun)"""
import json,sys,os,subprocess,shutil,math,cv2,numpy as np
TOWN=os.environ['TP_REPO']; HERE=os.path.dirname(os.path.abspath(__file__)).replace('\\','/'); PR=HERE+'/gd'; GD=os.environ['GODOT']; OUT=HERE+'/pic/'; os.makedirs(OUT,exist_ok=True); shutil.copyfile((os.environ.get('TP_PORTRAIT_TOOLS') or TOWN+'/tools/characters/portrait')+'/people_look.gd',PR+'/people_look.gd'); r=math.pi/180; ROOT=json.load(open(HERE+'/root.json')); o_=ROOT.get('-_0.50',[0,0]); P,sh=[],[]
V=dict(front=(180,(0,1.48,-1.2),(0,1.455,0),11,900,900),sun=(0,(0,1.48,1.2),(0,1.455,0),11,900,900),tgt=(206,(0,1.52,-1.55),(-.012,1.432,0),14.8,750,990),other=(135,(0,1.48,-1.2),(0,1.445,0),12.5,750,900),side=(90,(0,1.48,-1.2),(0,1.42,0),15.5,750,900),half=(135,(0,1.48,-1.2),(0,1.42,0),15.5,750,900),back=(0,(0,1.48,-1.2),(0,1.42,0),15.5,750,900),top=(180,(0,1.75,-1.0),(0,1.5,0),14,800,800),run=(40,(0,1.40,2.2),(0,1.25,0),24,700,900),town=(192,(0,1.50,-2.6),(0,1.26,0),21,489,670))
fs=sys.argv[2].split(',')
for v in sys.argv[3:]:
    y,e,t,fov,w,h=V[v]; cl,ti=('run',.3) if v=='run' else ('-',.5); o_=ROOT.get('%s_%.2f'%(cl,ti),[0,0])
    for f in fs: i=len(P); P.append(dict(file='res://characters/cast/%s.glb'%f,at=[i*6-(o_[0]*math.cos(y*r)+o_[1]*math.sin(y*r)),0,-(-o_[0]*math.sin(y*r)+o_[1]*math.cos(y*r))],yaw=y*r,clip=cl,time=ti,face={})); sh.append(dict(light='day',out=OUT+v+'_'+f+'.png',w=w,h=h,fov=fov,eye=[e[0]+i*6,*e[1:]],to=[t[0]+i*6,*t[1:]],only=[i]))
json.dump(dict(town=TOWN,people=P,lights=dict(day=dict(kind='day')),shots=sh),open(PR+'/p.json','w')); q=subprocess.run([GD,'--path',PR,'-s','res://people_look.gd','--',PR+'/p.json'],capture_output=True,text=True,encoding='utf8',errors='replace',timeout=150); print('\n'.join(l for l in (q.stdout+q.stderr).splitlines() if 'FAIL' in l or 'ERROR' in l or 'done' in l)[:900])
rows=[]
for v in sys.argv[3:]: rows.append(np.hstack([cv2.imread(OUT+v+'_'+f+'.png') for f in fs]))
w=max(x.shape[1] for x in rows); cv2.imwrite(sys.argv[1]+'.jpg',np.vstack([np.hstack([x,np.zeros((x.shape[0],w-x.shape[1],3),np.uint8)]) for x in rows]),[1,92])
