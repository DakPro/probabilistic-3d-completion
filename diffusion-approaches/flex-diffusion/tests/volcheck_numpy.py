import numpy as np
from scipy.special import beta as B
def fexp(x,p): return np.sign(x)*np.abs(x)**p
def bend(x,y,z,k,a,axis):
    if axis=='z': u,v,w=x,y,z
    elif axis=='x': u,v,w=y,z,x
    else: u,v,w=z,x,y
    if abs(k)<1e-9: return x,y,z
    r=u*np.cos(a)+v*np.sin(a); rho=1/k-r; g=w*k; R=1/k-rho*np.cos(g)
    u2=u+(R-r)*np.cos(a); v2=v+(R-r)*np.sin(a); w2=rho*np.sin(g)
    if axis=='z': return u2,v2,w2
    if axis=='x': return w2,u2,v2
    return v2,w2,u2
def mesh_vol(a,e,tap,bk,ba,n=1200):
    eta=np.linspace(-np.pi/2,np.pi/2,n); om=np.linspace(-np.pi,np.pi,2*n)
    E,O=np.meshgrid(eta,om,indexing='ij')
    x=a[0]*fexp(np.cos(E),e[0])*fexp(np.cos(O),e[1]); y=a[1]*fexp(np.cos(E),e[0])*fexp(np.sin(O),e[1]); z=a[2]*fexp(np.sin(E),e[0])
    x=x*(1+tap[0]*z/a[2]); y=y*(1+tap[1]*z/a[2])
    for ax,i in (('y',2),('x',1),('z',0)): x,y,z=bend(x,y,z,bk[i],ba[i],ax)
    P=np.stack([x,y,z],-1)
    p00=P[:-1,:-1];p10=P[1:,:-1];p01=P[:-1,1:];p11=P[1:,1:]
    v=np.einsum('...i,...i',p00,np.cross(p10,p11))+np.einsum('...i,...i',p00,np.cross(p11,p01))
    return abs(v.sum()/6)
def V_sq(a,e): return 2*a[0]*a[1]*a[2]*e[0]*e[1]*B(e[0]/2,e[0]+1)*B(e[1]/2,e[1]/2+1)
def M_zz(a,e): return 2*a[0]*a[1]*a[2]**3*e[0]*e[1]*B(3*e[0]/2,e[0]+1)*B(e[1]/2,e[1]/2+1)
def V_flex(a,e,tap,bk,ba):
    V=V_sq(a,e)+tap[0]*tap[1]*M_zz(a,e)/a[2]**2
    V-= bk[2]*np.cos(ba[2])*(tap[0]+tap[1])*M_zz(a,e)/a[2]   # first (y-axis) bend, exact
    return V
rng=np.random.default_rng(0)
for trial in range(6):
    a=rng.uniform(0.05,0.3,3); e=rng.uniform(0.3,1.6,2); tap=rng.uniform(-0.8,0.8,2)
    bk=np.zeros(3); ba=rng.uniform(-np.pi,np.pi,3)
    if trial>=2: bk[2]=rng.uniform(0.5,1.5)/ (a.max()*1.6)    # y bend only
    if trial>=4: bk[:]=rng.uniform(0.2,0.8,3)/(a.max()*1.6)  # all bends
    m=mesh_vol(a,e,tap,bk,ba); print(trial, f"mesh {m:.6e} closed {V_flex(a,e,tap,bk,ba):.6e} relerr {abs(V_flex(a,e,tap,bk,ba)-m)/m:.2e}  plainSQ relerr {abs(V_sq(a,e)-m)/m:.2e}")
