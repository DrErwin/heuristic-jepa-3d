import cmath,cv2,math,numpy as np,struct
from pathlib import Path
from scipy.ndimage import binary_fill_holes as bfh
from scipy.optimize import linear_sum_assignment as lsa
A='ABCDEFGHIJKLMNOPQRSTUVWXYZ';C2=set('HINOSXZ');P=math.pi;H=P/2;K3=np.ones((3,3),np.uint8)
LUM=np.array([.299,.587,.114],np.float32)
BS=(-.25+.26j,.25+.26j);HM=(-.38+.28j,.38+.28j);MO=.001875;TW=2*math.tan(math.radians(24))/64;DX=.052;YS=-.155
wp=lambda a:(a+P)%(2*P)-P;w9=lambda a:(a+H/2)%H-H/2
nt=lambda t,c:wp(t)if abs(wp(t-c))<=abs(wp(t+P-c))else wp(t+P)
G=lambda x,s:cv2.GaussianBlur(x,(0,0),s,borderType=0)
U=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=1),1e-6)
UZ=lambda x:U(x-x.mean(-1,keepdims=1))
sm=lambda S:(e:=np.exp(S-S.max()),s:=e.sum(1),p:=s/s.sum(),c:=int(p.argmax()),A[c],int(S[c].argmax()),p)[4:]
q1a=lambda a,z:cmath.phase(z-BS[a])
def fk(a,q):
 q1,q2,q3,_,_,q6=map(float,q[:6]);r=.3*math.sin(q2)+.3*math.sin(q2+q3);z=BS[a]+r*cmath.exp(1j*q1)
 return z.real,z.imag,.01+.3*math.cos(q2)+.3*math.cos(q2+q3),wp(q1+P-q6)
def ik(a,z,zz,q6,g):
 d=z-BS[a];q1=cmath.phase(d);r=max(abs(d),.04);dz=zz-.01
 c3=max(-1.,min(1.,(min(r*r+dz*dz,.59**2)-.18)/.18));q3=min(2.95,max(.15,math.acos(c3)))
 q2=min(1.65,max(-.6,math.atan2(r,dz)-math.atan2(.3*math.sin(q3),.3+.3*c3)))
 return np.array([q1,q2,q3,min(2.8,max(-.5,P-q2-q3)),0.,min(3.14,max(-3.14,q6)),min(.036,max(.004,g))],np.float32)
ih=lambda a:ik(a,HM[a],.22,((q1a(a,HM[a])+H)%P)-H,.034)
def pq6(a,tz,pz,yw,r,ch,ax,qr=0.):
 q1h,q1p=q1a(a,tz),q1a(a,pz);pa=yw+ax*H;dl=wp(-yw-r*H)
 if ch in C2:dl=nt(dl,0.)
 cs=[(max(abs(qh),abs(qp_))+(.08*abs(qh-qr)),qh,qp_,wp(q1h+P-qh),wp(q1p+P-qp_))for k in range(-2,3)if abs(qh:=wp(q1h+P-pa)+k*P)<=3.1 and abs(qp_:=qh+q1p-q1h-dl)<=3.1]
 return min(cs)[1:]if cs else(qh:=((q1h+P-pa+H)%P)-H,max(-3.1,min(3.1,qh+q1p-q1h-dl)),pa,wp(pa+dl))
vh=lambda w:float((w[12:52,12:52]@LUM>110).mean())>=.2
def amsk(qp):
 ms=np.zeros((240,320),np.uint8)
 for a in 0,1:
  q1,q2,q3=map(float,qp[a*7:a*7+3]);e=cmath.exp(1j*q1);r1=.3*math.sin(q2);z1=.135+.3*math.cos(q2);r2=r1+.3*math.sin(q2+q3);z2=z1+.3*math.cos(q2+q3)
  pv=[(int(round(159.5+p.real*(1.182/max(1.2-pz,.15))/MO)),int(round(119.5-p.imag*(1.182/max(1.2-pz,.15))/MO)))for p,pz in((BS[a],.135),(BS[a]+r1*e,z1),(BS[a]+r2*e,z2),(BS[a]+r2*e,z2-.125))]
  for i,rd in((0,.048),(1,.044),(2,.05)):cv2.line(ms,pv[i],pv[i+1],1,max(3,int(round(2*rd/MO))))
 return ms>0
def det(im,qp,wr=-1,n=16,om=None):
 L=im@LUM;h,w=L.shape;Y,X=np.mgrid[:h,:w]
 if wr>=0:
  ex,ey,ez,ea=fk(wr,qp[wr*7:wr*7+7]);m=max(.025,ez+.023)*TW;z0,rt,u0,v0,tp=ex+1j*ey,ea,31.5,31.5,.042/m
  ip=max(4.,(float(qp[wr*7+6])-.002)/m);oc=(abs(Y-v0)<=h*.28)&((X<=u0-ip)|(X>=u0+ip));lo,hi=np.percentile(L[~oc],(15,88))
  if hi-lo<28:return[]
  fg=bfh((L>min(lo,118)+28)&~oc,K3)&~oc;ks=min(25,max(7,round(tp*.45)|1));Ls=L;lb_=G(cv2.dilate(Ls,cv2.getStructuringElement(2,(ks,ks))),1);th=max(24,.28*(hi-lo))
 else:
  m,z0,rt,u0,v0,tp=MO,0j,0.,159.5,119.5,22.4;oc=(amsk(qp)if om is None else om)|((im.max(2).astype(np.int16)-im.min(2).astype(np.int16))>72)
  fg=bfh((L>138)&~oc,K3)&~oc;Ls=G(L,.7);lb_=G(cv2.dilate(Ls,cv2.getStructuringElement(2,(11,11))),1);th=np.maximum(52,.42*np.maximum(lb_-60,50))
 ist=np.maximum(lb_-Ls,0);ikm=cv2.erode(fg.astype(np.uint8),K3)&(ist>=th)&~oc
 nc,lb,st,_=cv2.connectedComponentsWithStats(cv2.dilate(ikm,K3)if wr>=0 else ikm,8);rs=[]
 for i in range(1,nc):
  cm=(lb==i)&(ikm>0)if wr>=0 else lb==i;a=int(cm.sum())if wr>=0 else st[i,4]
  if(a<10)if wr>=0 else not(4<=a<=420 and max(st[i,2],st[i,3])<=tp*1.18):continue
  ys,xs=np.nonzero(cm);ws=ist[ys,xs];sc=float(ws.sum())+1e-6
  if wr<0 and sc<260:continue
  c=complex(ws@xs/sc,ws@ys/sc);d=abs(c-complex(u0,v0))
  if wr<0 or d<=.46*tp:rs.append((d-.002*sc if wr>=0 else-sc,c,sc))
 if not rs:return[]
 rs.sort(key=lambda t:t[0])
 if wr>=0:c0=rs[0][1];ys,xs=np.nonzero(ikm);kp=np.hypot(xs-c0.real,ys-c0.imag)<=.44*tp;ws=ist[ys[kp],xs[kp]];sw=float(ws.sum())+1e-6;sd=[(complex(ws@xs[kp]/sw,ws@ys[kp]/sw)if kp.sum()>9 else c0,1.)]
 else:
  sd,us=[],([0]*len(rs))
  for i,(_,c0,s0)in enumerate(rs):
   if us[i]:continue
   us[i]=1;wc,ws=c0*s0,s0
   for j in range(i+1,len(rs)):
    if not us[j]and abs(rs[j][1]-c0)<.56*tp:us[j]=1;wc+=rs[j][1]*rs[j][2];ws+=rs[j][2]
   sd.append((wc/ws,ws))
 def ang(c):
  r=math.ceil(tp*.9)+2;x0,x1,y0,y1=max(0,int(c.real)-r),min(w,int(c.real)+r+1),max(0,int(c.imag)-r),min(h,int(c.imag)+r+1)
  if x1-x0<9 or y1-y0<9:return 0.
  pa=L[y0:y1,x0:x1];gx,gy=cv2.Sobel(pa,5,1,0,3),cv2.Sobel(pa,5,0,1,3);mg=np.hypot(gx,gy);ry,rx=np.mgrid[y0:y1,x0:x1];rr=np.hypot(rx-c.real,ry-c.imag)
  rg=(rr>=.36*tp)&(rr<=.8*tp)&~(cv2.dilate(ikm[y0:y1,x0:x1],K3)>0)
  if not rg.any():return 0.
  sl=rg&(mg>=max(np.percentile(mg[rg],70),14));sl=sl if sl.sum()>7 else rg&(mg>=8)
  return w9(float(np.angle((mg[sl]**2*np.exp(4j*np.arctan2(-gy[sl],gx[sl]))).sum()))/4)if sl.any()else 0.
 out,bd,hf,br,ir=[],max(2,round(.28*tp)),tp/2,math.ceil(tp*.9),max(2,round(.38*tp));sz=2*br+1;of=np.ones((h,w),np.uint8)
 for c,isc in sd:
  if wr<0 and fg[max(0,round(c.imag)-2):min(h,round(c.imag)+3),max(0,round(c.real)-2):min(w,round(c.real)+3)].mean()<.35:continue
  an=ang(c);M=cv2.getRotationMatrix2D((c.real,c.imag),-math.degrees(an),1);M[:,2]+=[br-c.real,br-c.imag]
  pf=cv2.warpAffine(fg.astype(np.float32),M,(sz,sz),0);pl=cv2.warpAffine(L,M,(sz,sz),1,borderMode=1);vf=cv2.warpAffine(of,M,(sz,sz),0)>0
  if wr<0 and pf[br-ir:br+ir+1,br-ir:br+ir+1].mean()<.62:continue
  dd=[0.,0.]
  for ax in 0,1:
   s_=slice(max(0,br-bd),min(sz,br+bd+1));pr_,fp,vp=[(a[s_]if ax<1 else a[:,s_]).mean(ax)for a in(pl,pf,vf)]
   gr=np.diff(pr_);ve=np.zeros(len(gr),bool);ve[3:-2]=(vp[1:-5]>=.85)&(vp[5:-1]>=.85);ev={}
   for sg,x0 in((1,-hf),(-1,hf)):
    l0,l1=max(0,round(br+x0-.22*tp)),min(len(gr),round(br+x0+.22*tp)+1)
    if l1>l0 and ve[l0:l1].any():g=np.where(ve[l0:l1],sg*gr[l0:l1],-1e9);ix=l0+int(g.argmax());o=slice(max(0,ix-4),max(1,ix-1))if sg>0 else slice(min(sz-1,ix+2),min(sz,ix+5));ev[sg]=(g.max()>18 and fp[o].mean()<.45 and pr_[o].mean()<145,ix+.5)
    else:ev[sg]=(0,0.)
   (lo,lx),(hi,hx)=ev[1],ev[-1]
   dd[ax]=np.clip(.5*(lx+hx)-br if lo and hi and .8*tp<=hx-lx<=1.2*tp else(lx+hf-br if lo and(not hi or abs(br-lx-hf)<=abs(hx-br-hf))else hx-hf-br if hi else 0),-.25*tp,.25*tp)
  c+=complex(dd[0],dd[1])*cmath.exp(-1j*an);c=complex(np.clip(c.real,0,w-1),np.clip(c.imag,0,h-1));an=ang(c)
  M=cv2.getRotationMatrix2D((c.real,c.imag),-math.degrees(an),n/(tp*.86));M[:,2]+=[(n-1)/2-c.real,(n-1)/2-c.imag]
  cr=np.clip(np.round(cv2.warpAffine(L,M,(n,n),cv2.INTER_AREA if n<tp*.86 else cv2.INTER_CUBIC,borderMode=1)),0,255).astype(np.uint8)
  wz=z0+m*(c.real-u0-1j*(c.imag-v0))*cmath.exp(1j*rt);ym=w9(an+rt);qk=int(round(wp(an+rt-ym)/H))%4
  if qk:cr=np.ascontiguousarray(np.rot90(cr,qk))
  if wr>=0:return[(wz,ym,cr,(0,0),isc)]
  bk=tuple(any(sum((fg[py,px]if not oc[py,px]else 0)if 0<=(px:=round((q:=c+(sg*rr-1j*tt)*cmath.exp(-1j*(ym+ax*H))/m).real))<w and 0<=(py:=round(q.imag))<h else 1 for rr in(.024,.03,.036,.042)for tt in(-.008,0,.008))>=2 for sg in(-1,1))for ax in(0,1))
  out.append((wz,ym,cr,bk,isc))
 out.sort(key=lambda t:-t[4]);rs=[]
 for d in out:
  if all(abs(d[0]-q[0])>=.032 for q in rs):rs.append(d)
 return rs
class DualArmPolicy:
 def __init__(s,path):
  b=Path(path).read_bytes();n,k,_,sq=struct.unpack_from('<2sBBBH',b)[1:];s.p=(n,k,sq/256,b[7]/255);d,z,a=b[8],int.from_bytes(b[9:],'big'),[]
  for _ in range(k*n*n):q,r=divmod(z,d);a.append(r==0);z=q if r==0 else z-q-1
  raw=(np.cumsum(np.reshape(a,(k,n,n)),1)&1).astype(np.float32);cx=(n-1)/2;ti,tx,ty,pn=[],[],[],[]
  for sx in(.76,.88,1.,1.13,1.27):
   for sy in(.88,1.,1.12):
    M=np.array([[1/sx,0,cx*(1-1/sx)],[0,1/sy,cx*(1-1/sy)]],np.float32)
    bl=np.array([.55*G(w,.6)+.45*G(w,1.15)for w in(cv2.warpAffine(t,M,(n,n),1,borderValue=0.)for t in raw)],np.float32)
    ti.append(UZ(bl.reshape(k,-1)));tx.append(U(np.array([cv2.Sobel(t,5,1,0,3)for t in bl]).reshape(k,-1)));ty.append(U(np.array([cv2.Sobel(t,5,0,1,3)for t in bl]).reshape(k,-1)));pn.append(3.*(math.log(sx)**2+math.log(sy)**2))
  s.ti,s.tx,s.ty=np.concatenate(ti),np.concatenate(tx),np.concatenate(ty);s.pn=np.array(pn,np.float32);s.ns=len(pn);s.reset('JEPA')
 def scr(s,cr):
  n,k,sc,ew=s.p;g=cr.astype(np.float32);lo,hi=np.percentile(g,(5,92));nm=np.clip((hi-g)/max(hi-lo,8),0,1);best=None
  for gm,gp in((.65,0.),(1.5,.2)):
   pk=np.pad(G(np.power(nm,gm,dtype=np.float32),.55),1);gx,gy=cv2.Sobel(pk,5,1,0,3),cv2.Sobel(pk,5,0,1,3);F,X,Y=[np.empty((20,n*n),np.float32)for _ in'FXY'];i=0
   for r in range(4):
    q=(-r)%4;p=np.rot90(pk,q);a,b=np.rot90(gx,q),np.rot90(gy,q);px,py=[(a,b),(b,-a),(-a,-b),(-b,a)][q]
    for dx,dy in(0,0),(-1,0),(1,0),(0,-1),(0,1):sl=slice(1-dy,1-dy+n),slice(1-dx,1-dx+n);F[i]=p[sl].ravel();X[i]=px[sl].ravel();Y[i]=py[sl].ravel();i+=1
   S=(sc*((1-ew)*(s.ti@UZ(F).T)+ew*.5*(s.tx@U(X).T+s.ty@U(Y).T))).reshape(s.ns,k,4,5)-s.pn[:,None,None,None]-gp
   S=S.max((0,3));best=S if best is None else np.maximum(best,S)
  return best.astype(np.float32)
 def reset(s,w):
  s.w=w.strip().upper();L=len(s.w);s.sl=[complex((k-(L-1)/2)*DX,YS)for k in range(L)];s.own=[int(z.real>.001)for z in s.sl]
  s.T,s.ni,s.tk,s.tr,s.rj,s.rc,s.wt,s.sw,s.pw,s.sb,s.ld,s.pt,s.lp={},1,[None,None],{},set(),{},[0,0],[0,0],[None,None],0,[],[0,0],{}
  s.sg=[None,None];s.q=np.concatenate([ih(0),ih(1)]);s.qe=s.q.copy();s.st=0
 def pk(s,rz,sk=-1,mm=0.,cx=0,ov=None,om=None,ex=(),oa=-1):
  ps=[t[0]for i,t in s.T.items()if i!=sk]+list(ex);xs,ys=(np.linspace(-.12,.12,13),np.linspace(-.04,.12,9))if cx else(np.linspace(-.24,.24,19),np.linspace(-.04,.15,10))
  def sc(q):
   if oa>=0 and abs(q-BS[oa])>.46:return-1e6
   md=min((abs(q-a)for a in ps),default=.25);u,v=round(159.5+q.real/MO),round(119.5-q.imag/MO)
   oc=0. if ov is None or not(0<=u<320 and 0<=v<240)else(10. if om[max(0,v-10):v+11,max(0,u-10):u+11].any()else 10.*(float((ov[max(0,v-16):v+17,max(0,u-16):u+17]@LUM>140).mean())>.04))
   return min(md,.085)-(.28 if cx else .06)*abs(q-rz)-10*(md<(.074 if cx else .068))-1.5*(md<.082)-(mm and abs(q-rz)<mm)-oc
  return max(((sc(q),q)for x in xs for y in ys for q in[complex(float(x),float(y))]),key=lambda t:t[0])[1]
 def ppl(s,a,tz,pz,ym,r,ch,bk,rp,qr):
  cs=[(-(abs(math.sin(pl))>=.707)if rp else 0,max(abs(qh),abs(qp_)),abs(qh-qr),qh,qp_,pa,pl)for ax in(0,1)if not bk[ax]for qh,qp_,pa,pl in[pq6(a,tz,pz,ym,r,ch,ax,qr)]]
  return min(cs)[3:]if cs else pq6(a,tz,pz,ym,r,ch,0,qr)
 def act(s,o):
  qp,st=s.q,s.st;s.st+=1;T,n=s.T,s.p[0]
  if o.target_word and o.target_word.strip().upper()!=s.w:s.reset(o.target_word)
  dt_=lambda i:[s.tr.pop(k)for k,v in list(s.tr.items())if v[0]==i]
  br=lambda i,t,w,k:next((r for r in sorted(range(4),key=lambda x:-t[2][A.index(w),x])if(k,i,r)not in s.rj),-1)
  al=lambda S,o0,n0:np.roll(S,-(int(round(wp(n0-o0)/H))%4),1)
  def bke(i,t):
   bk=list(t[5])
   for j,u in T.items():
    if j==i or u[6]:continue
    dv=(u[0]-t[0])*cmath.exp(-1j*t[1])
    if abs(dv)<.072:
     if abs(dv.imag)<.036 and .02<abs(dv.real)<.068:bk[0]=1
     if abs(dv.real)<.036 and .02<abs(dv.imag)<.068:bk[1]=1
   return tuple(bk)
  ees=[fk(a,qp[a*7:a*7+7])for a in(0,1)];exy=[complex(e[0],e[1])for e in ees];wm=(o.wrist_l,o.wrist_r)
  wd=[float((np.abs(wm[a].astype(np.int16)-s.pw[a].astype(np.int16)).max(2)>4).mean())if s.pw[a]is not None else 1. for a in(0,1)]
  def go(a,z,zz,qt,j,sl=0):
   ex,ey,ez,_=ees[a];cq,cj=float(qp[a*7+5]),float(qp[a*7+6]);sg=s.sg[a]
   if sg is None or abs(z-sg[0])>.008 or abs(zz-sg[1])>.006 or abs(qt-sg[2])>.12:
    vxy,vz,vq=(.032,.018,.28)if sl else(.044,.030,.36)
    dr=max(3,math.ceil(max(abs(z-exy[a])/vxy,abs(zz-ez)/vz,abs(qt-cq)/vq)))
    sg=s.sg[a]=[z,zz,qt,exy[a],ez,cq,cj,st,dr]
   else:sg[0],sg[1],sg[2]=z,zz,qt
   u=min(1.,(st-sg[7]+1)/sg[8]);f=u*u*(3-2*u)
   nz=sg[3]+(z-sg[3])*f;nzz=sg[4]+(zz-sg[4])*f;nq=sg[5]+(qt-sg[5])*f;nj=sg[6]+(j-sg[6])*f
   if zz<ez and min(zz,ez)<.045:
    dzl=-.008 if ez<.038 else-.015;nzz=max(nzz,ez+dzl)
    if ez<.032 and abs(nz-exy[a])>.008:nz=exy[a]+(nz-exy[a])*.008/abs(nz-exy[a])
   return ik(a,nz,nzz,nq,nj)
  hm=lambda a:go(a,HM[a],.22,float(ih(a)[5]),.034);idle=s.tk[0]is None and s.tk[1]is None;om=amsk(s.q)|amsk(s.qe)
  occ=lambda z:(u:=round(159.5+z.real/MO),v:=round(119.5-z.imag/MO),0<=u<320 and 0<=v<240 and(om[v,u]or float((o.overhead[max(0,v-7):v+8,max(0,u-7):u+8]@LUM).mean())>125))[2]
  if(idle and st%3==0)or st==0 or any(t and t[8][0][4]=='H'and st%5==0 for t in s.tk)or st%9==0:
   ds=det(o.overhead,qp,-1,n,om);dm,sn={},set()
   for _,m,i in sorted((abs(d[0]-T[i][0]),m,i)for m,d in enumerate(ds)for i in T if abs(d[0]-T[i][0])<=.026):
    if m not in dm and i not in sn:dm[m]=i;sn.add(i)
   hl={t[1]for t in s.tk if t and t[8][0][4]in'LTP'}
   for m,(z,ym,cr,bk,_)in enumerate(ds):
    if m in dm:
     if(i:=dm[m])in hl:continue
     t=T[i];oy,sh,oc_=t[1],abs(z-t[0]),t[6]
     if sh>.009 or abs(w9(ym-oy))>.24:t[3]=0
     if sh>.016:dt_(i);t[7]=0
     t[2]=s.scr(cr)if(not oc_ and(not t[3]or sh>.009))else(al(t[2],oy,ym)if t[3]else t[2]);t[0],t[1],t[4],t[5],t[6]=z,ym,st,bk,0
    else:i=s.ni;s.ni+=1;T[i]=[z,ym,s.scr(cr),0,st,bk,0,0,-100,-100];sn.add(i)
   s.ld=[(t[0],sm(t[2])[0])for t in T.values()if not t[6]]
   for i in[i for i in T if i not in sn and i not in hl]:
    u,v=round(159.5+T[i][0].real/MO),round(119.5-T[i][0].imag/MO)
    if not(0<=u<320 and 0<=v<240)or om[v,u]:T[i][6]+=1;T[i][4]=st
    elif st-T[i][4]>=(80 if T[i][3]else 40):del T[i];dt_(i)
  L=len(s.sl);gd,op,bd=[-1]*L,[[]for _ in range(L)],[]
  for i,t in T.items():
   if t[0].imag<-.115 and abs(t[0].real)<=(L/2+.6)*DX:d,k=min((abs(t[0]-sz),j)for j,sz in enumerate(s.sl));(op[k].append((i,t))if d<.026 else bd.append(i))
  nd=[]
  for k,sz in enumerate(s.sl):
   w,te,ok=s.w[k],s.tr.get(k),-1;wi=A.index(w)
   for i,t in op[k]:
    if abs(t[0]-sz)>.01:continue
    ch,rb,pr=sm(t[2]);le=lambda r:min(abs(wp(t[1]+r*H)),abs(wp(t[1]+(r-2)*H)))if w in C2 else abs(wp(t[1]+r*H))
    if(te and te[0]==i and le(te[1])<=.22 and(ch==w or pr[wi]>=.2 or st-s.lp.get(k,-99)<20))or(ch==w and le(rb)<=.22):ok=i;break
   if ok>=0:gd[k]=ok
   elif st-s.lp.get(k,-99)<20 and te and any(i==te[0]for i,_ in op[k]):gd[k]=te[0]
   else:nd.append(k);te and all(i!=te[0]for i,_ in op[k])and s.tr.pop(k)
   bd.extend(i for i,_ in op[k]if i!=gd[k])
  nbo=lambda k:(k>0 and(gd[k-1]>=0 or occ(s.sl[k-1])))or(k+1<L and(gd[k+1]>=0 or occ(s.sl[k+1])))
  ndw={s.w[k]for k in nd}
  def mk(a,kd,i,sl,dz,ch,r=None):
   t=T[i];ru=sm(t[2])[1]if r is None else r;qh,qp_,pa,pl=s.ppl(a,t[0],dz,t[1],ru,ch,bke(i,t),kd=='p',float(qp[a*7+5]));s.wt[a]=s.sw[a]=s.pt[a]=0;s.sg[a]=None;s.tk[a]=[kd,i,sl,ch,ru,0,pa,pl,[[t[0],.095,qh,.034,'H']],dz,qp_]
  def sok(x0,x1,oa):
   if not(ot:=s.tk[oa]):return 1
   ox=[ot[8][0][0].real,ot[9].real,ees[oa][0]]+([T[ot[1]][0].real]if ot[1]in T else[]);return(max(x0,x1)+.12<=min(ox))if oa else(max(ox)+.12<=min(x0,x1))
  def clr_nb(a,i,bi,ex_,oa):
   t=T[i];cs=[(bke(j,u)==(1,1),sm(u[2])[0]in ndw,abs(u[0]-t[0]),j)for j,u in T.items()if j!=i and j not in bi and j not in set(gd)and not u[6]and abs(u[0]-t[0])<.074 and abs(u[0]-BS[a])<=.5]
   if not cs:return 0
   _,_,_,j=min(cs);dz=s.pk(T[j][0],j,ov=o.overhead,om=om,ex=ex_,oa=a)
   if sok(T[j][0].real,dz.real,oa):mk(a,'c',j,None,dz,sm(T[j][2])[0]);return 1
   return 0
  for a in 0,1:
   oa=1-a
   if s.tk[a]or ees[a][2]<.055:continue
   ot=s.tk[oa];bi={ot[1]}if ot else set();bk_={ot[2]}if ot and ot[2]is not None else set();ex_=(ot[9],)if ot else()
   ba=[i for i in bd if i not in bi and int(T[i][0].real>.001)==a and abs(T[i][0]-BS[a])<=.5]
   if ba:
    i=min(ba,key=lambda j:(bke(j,T[j])==(1,1),T[j][7],abs(T[j][0]-exy[a])));t=T[i];dk=next((k for k in nd if k not in bk_ and s.own[k]==a and t[3]>=1 and sm(t[2])[0]==s.w[k]and br(i,t,s.w[k],k)>=0),None)
    okd=dk is not None and all(j==i or abs(T[j][0]-s.sl[dk])>=.038 for j in T)and not occ(s.sl[dk]);dz=s.sl[dk]if okd else s.pk(t[0],i,ov=o.overhead,om=om,ex=ex_,oa=a)
    if sok(t[0].real,dz.real,oa):mk(a,'p'if okd else'c',i,dk if okd else None,dz,s.w[dk]if okd else sm(t[2])[0],br(i,t,s.w[dk],dk)if okd else None)
    continue
   nf=[k for k in nd if k not in bk_ and all(abs(t[0]-s.sl[k])>=.038 for j,t in T.items()if j not in bi)and not occ(s.sl[k])];pl=[(i,t)for i,t in T.items()if i not in set(gd)and i not in bi and not t[6]]
   did=0
   if nf and pl:
    C,rm=np.full((len(nf),len(pl)),1e6),np.full((len(nf),len(pl)),-1)
    for j,k in enumerate(nf):
     w=s.w[k];wi=A.index(w);sz=s.sl[k];nb_=nbo(k)
     for m,(i,t)in enumerate(pl):
      if(rc:=br(i,t,w,k))<0:continue
      ch,_,pr=sm(t[2])
      if ch!=w and pr[wi]<.08:continue
      if ch!=w and t[3]>=1 and pr[wi]<.18:continue
      bk_=bke(i,t);rm[j,m]=rc;C[j,m]=-math.log(max(pr[wi],1e-4))+(1.2 if ch!=w else 0)+(.8 if nb_ and abs(math.sin(s.ppl(a,t[0],sz,t[1],rc,w,bk_,1,float(qp[a*7+5]))[3]))<.707 else 0)+.35*abs(t[0]-sz)+.08*abs(t[0]-exy[a])+.35*sum(bk_)+1.4*t[7]+2*(st-t[8]<12)
    cd=[]
    for r,c in zip(*lsa(C)):
     if C[r,c]>=1e5:continue
     k,i,rc=nf[r],pl[c][0],int(rm[r,c]);tz_=T[i][0];ra=abs(tz_-BS[a])
     if s.own[k]==a and ra<=.5:
      if sok(tz_.real,(dz:=s.sl[k]).real,oa):cd.append((0,C[r,c],'p',i,k,dz,s.w[k],rc))
     elif s.own[k]!=a and abs(tz_-BS[oa])>.49 and ra<=.5:
      dz=s.pk((.03+.07j)if a<1 else(-.03+.01j),i,cx=1,ov=o.overhead,om=om,ex=ex_,oa=oa)
      if sok(tz_.real,dz.real,oa):cd.append((1,C[r,c],'h',i,k,dz,s.w[k],rc))
    if cd:
     _,_,kd,i,k,dz,ch,rc=min(cd);ti_=T[i]
     if(bke(i,ti_)==(1,1)or(ti_[7]>=1 and any(j!=i and not u[6]and abs(u[0]-ti_[0])<.064 for j,u in T.items())))and clr_nb(a,i,bi,ex_,oa):did=1
     else:mk(a,kd,i,k,dz,ch,rc);did=1
   if not did and nf:
    uv=[(float(max(sm(t[2])[2][A.index(s.w[k])]for k in nf))-.15*(bke(i,t)==(1,1))-.06*sum(bke(i,t))-.1*abs(t[0]-exy[a])-.3*t[7],i)for i,t in pl if t[3]==0 and t[0].imag>-.115 and abs(t[0]-BS[a])<=.5 and((t[0].real>.001)==(a==1)or abs(t[0]-BS[oa])>.49)and sm(t[2])[0]not in{s.w[k]for k in nf}and st-t[8]>=10]
    if uv:
     _,i=max(uv);tz_=T[i][0];k0=max(nf,key=lambda k:sm(T[i][2])[2][A.index(s.w[k])])
     if sok(tz_.real,tz_.real,oa):mk(a,'s',i,k0,tz_,s.w[k0]);did=1
    elif pl:
     bkd=[i for i,t in pl if t[3]>=1 and bke(i,t)==(1,1)and abs(t[0]-BS[a])<=.5 and((t[0].real>.001)==(a==1)or abs(t[0]-BS[oa])>.49)]
     for i in bkd:
      if clr_nb(a,i,bi,ex_,oa):did=1;break
  if idle and gd and not any(t[6]for t in T.values()):
   s.sb+=1;gds=set(gd);q=lambda k,i:float(sm(T[i][2])[2][A.index(s.w[k])])
   if nd and s.sb>=18 and not any(t[3]==0 and t[0].imag>-.115 for i,t in T.items()if i not in gds)and not any(sm(t[2])[0]==s.w[k]for k in nd for i,t in T.items()if i not in gds):cs=[(k not in s.tr and sm(T[i][2])[0]==s.w[k],q(k,i)+.35*s.rc.get(k,0),k,i)for k,i in enumerate(gd)if i>=0 and q(k,i)<.75]
   elif not nd and s.sb>=12:cs=[(k in s.tr,q(k,i)+.35*s.rc.get(k,0),k,i)for k,i in enumerate(gd)if i>=0 and q(k,i)<.72 and any(j not in gds and not u[6]and br(j,u,s.w[k],k)>=0 and float(sm(u[2])[2][A.index(s.w[k])])>q(k,i)+.12 for j,u in T.items())]
   else:cs=[]
   if cs:s.sb=0;_,_,k,i=min(cs);s.rc[k]=s.rc.get(k,0)+1;s.rj.add((k,i,s.tr.pop(k,(i,sm(T[i][2])[1]))[1]));mk(s.own[k],'c',i,None,s.pk(T[i][0],i,.085,ov=o.overhead,om=om),sm(T[i][2])[0])
  else:s.sb=0
  out=np.zeros(14,np.float32)
  for a in 0,1:
   if not(tk:=s.tk[a]):out[a*7:a*7+7]=hm(a);continue
   wim,t=wm[a],T.get(tk[1]);qz,qq,qt,ja,tg=tk[8][0];ex,ey,ez,ea=ees[a];cq=float(qp[a*7+5])
   def ab(fl=0,uv=0):
    if t:t[3]=0 if uv else t[3];t[7]=min(t[7]+fl,4);t[8]=st if fl else t[8]
    s.tk[a]=None;s.sg[a]=None;s.pt[a]=s.sw[a]=0;return hm(a)
   s.pt[a]+=1
   if s.pt[a]>130:out[a*7:a*7+7]=ab(1,1);continue
   if tg=='H':
    if not tk[5]and t and not t[6]:qz=tk[8][0][0]=t[0]
    elif not t and abs(exy[a]-qz)>.06:out[a*7:a*7+7]=ab();continue
    if abs(qz-exy[a])>.002 or abs(ez-qq)>.002 or abs(qt-cq)>.05:s.wt[a]=s.sw[a]=0;out[a*7:a*7+7]=go(a,qz,qq,qt,ja);continue
    s.wt[a]+=1;s.sw[a]=s.sw[a]+1 if wd[a]<.012 else 0
    if(s.sw[a]<3 and s.wt[a]<20)or s.wt[a]<6:out[a*7:a*7+7]=go(a,qz,qq,qt,ja);continue
    s.wt[a]=s.sw[a]=0
    if not(ds:=det(wim,qp,a,n)):out[a*7:a*7+7]=ab(1,1);continue
    wz,ym,cr,_,_=ds[0];sc=s.scr(cr)
    if not t:i=s.ni;s.ni+=1;t=T[i]=[wz,ym,sc,1,st,(0,0),0,0,-100,-100];tk[1]=i
    else:t[0],t[1],t[2],t[3],t[4],t[6]=wz,ym,sc,max(t[3],1),st,0
    if abs(wz-qz)>.0025 and tk[5]==0:tk[5]=1;tk[8][0][0]=wz;out[a*7:a*7+7]=go(a,wz,qq,qt,ja);continue
    ch,rb,pr=sm(sc);bkt=bke(tk[1],t)
    if tk[0]=='s':
     oa=1-a;ot=s.tk[oa];bk_={ot[2]}if ot and ot[2]is not None else set()
     mk_=next((k for k in nd if k not in bk_ and s.w[k]==ch and bkt!=(1,1)and br(tk[1],t,ch,k)>=0 and all(j==tk[1]or abs(T[j][0]-s.sl[k])>=.038 for j in T)and not occ(s.sl[k])and((s.own[k]==a and sok(wz.real,s.sl[k].real,oa))or(s.own[k]!=a and abs(wz-BS[oa])>.49))),None)
     if mk_ is None:out[a*7:a*7+7]=ab(0,0);continue
     if s.own[mk_]==a:tk[0],tk[2],tk[3],tk[9]='p',mk_,ch,s.sl[mk_]
     else:
      dz_h=s.pk((.03+.07j)if a<1 else(-.03+.01j),tk[1],cx=1,ov=o.overhead,om=om,ex=(ot[9],)if ot else(),oa=oa)
      if not sok(wz.real,dz_h.real,oa):out[a*7:a*7+7]=ab(0,0);continue
      tk[0],tk[2],tk[3],tk[9]='h',mk_,ch,dz_h
    if tk[0]in'ph':
     sk,w=tk[2],tk[3];wi=A.index(w);rc=br(tk[1],t,w,sk)
     if rc<0 or pr[wi]<.05 or(ch!=w and any(i!=tk[1]and not u[6]and u[0].imag>-.115 and br(i,u,w,sk)>=0 and(sm(u[2])[2][wi]>pr[wi]+.15 or(u[3]<1 and sm(u[2])[0]==w))for i,u in T.items())):out[a*7:a*7+7]=ab(1);continue
     tk[4]=rc;qh,qp_,pa,pl=s.ppl(a,wz,tk[9],ym,rc,w,bkt,tk[0]=='p',cq)
     if tk[0]=='p'and abs(math.sin(pl))<.707 and sk is not None and nbo(sk):dz_r=s.pk(wz,tk[1],.09,ov=o.overhead,om=om,oa=a);tk[0],tk[9]='h',dz_r;qh,qp_,pa,pl=s.ppl(a,wz,dz_r,ym,(rc+1)%4,w,bkt,0,cq)
    else:qh,qp_,pa,pl=s.ppl(a,wz,tk[9],ym,rb,ch,bkt,0,cq)
    tk[6],tk[7],tk[10]=pa,pl,qp_;tk[8]=[[wz,.0105,qh,.034,'D'],[wz,.0105,qh,.015,'C'],[wz,.08,qp_,.015,'L'],[tk[9],.08,qp_,.015,'T'],[tk[9],.0105,qp_,.015,'P'],[tk[9],.0105,qp_,.029,'R'],[tk[9],.074,qp_,.034,'U']]
    s.pt[a]=0;s.sg[a]=None;out[a*7:a*7+7]=go(a,wz,.0105,qh,.034,1);continue
   if tg=='C':
    s.wt[a]+=1;jg=max(.015,.034-(.019*min(1.,s.wt[a]/4)))
    if s.wt[a]>=8:tk[8].pop(0);s.pt[a]=s.wt[a]=s.sw[a]=0;s.sg[a]=None
    out[a*7:a*7+7]=go(a,qz,qq,qt,jg,1);continue
   if tg=='R':
    s.wt[a]+=1;jg=min(.029,.015+(.014*min(1.,s.wt[a]/3)))
    if s.wt[a]>=6:tk[8].pop(0);s.pt[a]=s.wt[a]=s.sw[a]=0;s.sg[a]=None
    out[a*7:a*7+7]=go(a,qz,qq,qt,jg,1);continue
   if(tg=='L'and ez>=.052 and not vh(wim))or(tg=='T'and not vh(wim)):out[a*7:a*7+7]=ab(1,1);continue
   d,dz,da=abs(qz-exy[a]),abs(ez-qq),abs(qt-cq)
   if tg=='T':
    if d<=.002 and da<=.05 and dz<=.002:s.wt[a]+=1;s.sw[a]=s.sw[a]+1 if wd[a]<.015 else 0
    else:s.wt[a]=s.sw[a]=0
    ok=(s.sw[a]>=3 and s.wt[a]>=6)or s.wt[a]>=12
   elif tg in'DP':s.wt[a]=s.wt[a]+1 if(d<=.002 and da<=.045 and dz<=.002)else 0;ok=s.wt[a]>=5
   else:ok=dz<=(.012 if tg=='U'else .008)
   if ok:
    tk[8].pop(0);s.pt[a]=s.wt[a]=s.sw[a]=0;s.sg[a]=None
    if not tk[8]:
     for i in[i for i,z in T.items()if i!=tk[1]and abs(z[0]-qz)<.028]:del T[i]
     if t:
      o_=sm(t[2])[1];nw=wp(t[1]+o_*H+tk[7]-tk[6]);nm=w9(nw);rs=(int(round(wp(nw-nm)/H))-o_)%4;t[0],t[1],t[4],t[6],t[7],t[9]=qz,nm,st,0,0,st
      if rs:t[2]=np.roll(t[2],rs,1)
      if tk[0]=='p':t[3]=max(t[3],1);s.tr[tk[2]]=(tk[1],(tk[4]+rs)%4);s.lp[tk[2]]=st
      elif tk[0]=='h':t[3]=max(t[3],1)
      else:dt_(tk[1])
     s.tk[a]=None;out[a*7:a*7+7]=hm(a);continue
   out[a*7:a*7+7]=go(a,*tk[8][0][:4],tg in'DP')
  s.pw=[o.wrist_l.copy(),o.wrist_r.copy()];s.q=out.copy();s.qe=(s.qe+.22*(out-s.qe)).astype(np.float32);return out
load_policy=DualArmPolicy