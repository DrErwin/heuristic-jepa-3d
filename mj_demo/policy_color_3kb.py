from math import*
from cmath import exp,phase as ph
import cv2,numpy as np
P=pi;H=P/2;B=(-.25+.26j,.25+.26j);Z=(.088,.0105,.0105,.08,.08,.0105,.0105,.075)
CA=((.7,.7),(-1,0),(-.5,-.9),(0,1));YY,XX=np.mgrid[:14,:14]-6.5
C=lambda v,l,u:max(l,min(u,v));W=lambda a:(a+P)%(2*P)-P
def ik(a,p,z,q,g):u=p-B[a];r=max(abs(u),.04);d=z-.01;l=C(acos(c:=C(min(r*r+d*d,.3481)/.18-1,-1,1)),.15,2.95);k=C(atan2(r,d)-atan2(.3*sin(l),.3+.3*c),-.6,1.65);return[ph(u),k,l,C(P-k-l,-.5,2.8),0,C(q,-3.14,3.14),C(g,.004,.036)]
def pq(a,t,p,y,r):j,k=ph(t-B[a]),ph(p-B[a]);c=[(abs(sin(k-q))<.7,abs(m)+abs(q),abs(m-r),m,q)for x in(0,1)for i in(-1,0,1)if max(abs(m:=W(j+P-y-x*H)+i*P),abs(q:=m+k-j+y))<3.1];return min(c)[3:]if c else(W(j+P-y),0)
def det(I):
 I=I[28:];r,g,b=I.astype(int).transpose(2,0,1);O={}
 for c,m,(dx,dy)in zip('JEPA',((b-g>90)&(b-r>80),(g-r>45)&(g-b>30),(r-g>75)&(b-g>-20),(r>170)&(g>145)&(b<100)),CA):
  if len(t:=np.argwhere(m))<180:continue
  (y,x),(h,d),an=cv2.minAreaRect(np.float32(t))
  if h*d<400 or max(h,d)>1.18*min(h,d):continue
  n=(radians(an)+P/4)%H-P/4;M=cv2.getRotationMatrix2D((x,y),-degrees(n),18/21);M[:,2]+=[8.5-x,8.5-y]
  p=cv2.warpAffine(I.astype('f'),M,(18,18),borderMode=1)[2:-2,2:-2];w=(p[...,0]<100 if c=='A'else p.min(2)>135).astype('f')
  O[c]=((x-159.5-1j*(y-91.5))*.001875,W(n+max(range(4),key=lambda k:(np.rot90(w,-k)*XX).sum()*dx+(np.rot90(w,-k)*YY).sum()*dy)*H))
 return O
class M:
 def __init__(s):s.reset()
 def reset(s,w='JEPA'):s.w=w.upper();s.k=[0,0];s.T={};s.pw=[None,None];s.q=np.array(ik(0,B[0]-.07j,.2,0,.034)+ik(1,B[1]-.07j,.2,0,.034));s.n=0
 def act(s,o):
  q=s.q;s.n+=1;T=s.T;R=[];E=[(B[a]+.3*(sin(k:=q[(j:=a*7)+1])+sin(k+q[j+2]))*exp(1j*q[j]),.01+.3*(cos(k)+cos(k+q[j+2])))for a in(0,1)]
  if s.n%4==1:
   for c,v in det(o.overhead).items():
    if all(not t or t[0]!=c or t[5]<1 for t in s.k)and all(abs((p:=v[0]-B[a])-C((p/(u:=E[a][0]-B[a]or 1)).real,0,1)*u)>.075 for a in(0,1)):T[c]=v
  for a in 0,1:
   g,f,(ep,ez),c6,wi=1-2*a,s.k[1-a],E[a],float(q[a*7+5]),(o.wrist_l,o.wrist_r)[a]
   wd=99 if s.pw[a]is None else float(np.abs(wi.astype(int)-s.pw[a]).mean());s.pw[a]=wi.astype(int)
   if not s.k[a]and ez>=.055:
    for i,c in enumerate(s.w):
     sl=.052*i-.078-.155j
     if c in T and c!=(f and f[0])and(abs(T[c][0]-sl)>.013 or abs(W(T[c][1]))>.2):
      p,y=T[c];ow=int(sl.real>0)
      d=sl if ow==a and abs(p-B[a])<=.5 else(max(cs,key=lambda h:min((abs(h-v[0])for v in T.values()),default=1))if ow!=a and abs(p-B[ow])>.49 and(cs:=[sg+j*1j for sg in(g*.04,0)for j in(-.04,.01,.06,.11)if abs(sg+j*1j-B[ow])<=.45])else 0)
      if d and(not f or max(g*p.real,g*d.real)+.12<=min(g*f[1].real,g*f[2].real,g*E[1-a][0].real)):s.k[a]=[c,p,d,*pq(a,p,d,y,c6),0,0,0,0];break
   if t:=s.k[a]:
    c,p,d,h,Q,n,wt,pt,sd=t;t[7]=pt+1;dz=abs(ez-Z[n]);ar=abs((p if n<4 else d)-ep)<.003 and abs((h if n<3 else Q)-c6)<.06 and dz<.004
    t[8]=sd=sd+1 if ar and wd<1.2 else 0;t[6]=wt=wt+1 if n in(2,6)or ar else 0
    if pt>115 or(2<n<5 and(n>3 or ez>.048)and(np.ptp(wi[16:48,16:48],2)>70).mean()<.2):T.pop(c,0);t=s.k[a]=0
    elif(n in(0,4)and(sd>1 or wt>15))or(n in(1,5)and wt>5)or(n==2 and wt>8)or(n==6 and wt>5)or(n in(3,7)and dz<.012):
     if n<1 and c in T:p,y=T[c];t[1],t[3],t[4]=p,*pq(a,p,d,y,c6)
     if n>6:T.pop(c,0);t=s.k[a]=0
     else:t[5:]=n+1,0,0,0
   pz,zz,qt,jg,sp,dm=(p if(n:=t[5])<4 else d,Z[n],h if n<3 else Q,.015 if 1<n<6 else(.029 if n==6 and d.imag<-.12 else.034),.044 if n==4 else(.018 if n in(1,5)else.05),.018 if n in(1,5)else.034)if t else(B[a]-.07j,.19,0,.034,.05,.034)
   R+=ik(a,ep+(pz-ep)*min(1,sp/(abs(pz-ep)or 1)),ez+C(zz-ez,-dm,dm),c6+C(qt-c6,-.42,.42),jg)
  s.q=O=np.array(R);return O
load_policy=M
