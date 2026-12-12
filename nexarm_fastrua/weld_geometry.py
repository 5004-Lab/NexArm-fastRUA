"""Parametric simulation fixtures. Millimetres, right-handed XYZ, no robot interface."""
from __future__ import annotations

import numpy as np

JOINTS = {
    'diagonal': ('板面对角焊', '两块三角板沿矩形对角线拼合，训练斜向跟踪。'),
    'butt': ('平板对接', '两块平板共面，先用直线测量稳态偏差。'),
    'fillet': ('T 形角焊', '立板与底板相交，沿内角的角平分方向保持枪姿。'),
    'incline': ('斜向角焊', 'T 形接头整体倾斜 30°，路径在高度方向连续变化。'),
    'lap': ('搭接角焊', '跟随上板边缘，留意焊枪与台阶的干涉。'),
    'vertical': ('内角立焊', '两块竖板形成内角，跟踪方向从下至上。'),
    'ring': ('管板环焊', '沿管根闭环跟踪，参考枪轴和切向随弧长连续旋转。'),
}
# A discrete swept envelope around the torch centreline (axial offset, radius).
PROBES = np.array([[0,1.2],[4,1.6],[8,2.6],[12,4.6],[18,4.6],[25,4.6],[32,4.6],[40,5.0],[48,5.0]])


def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def prism(xy, z0, z1):
    """Convex polygon with CCW winding; the same solid defines mesh and contact planes."""
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    points = np.vstack([np.column_stack((xy, np.full(n,z))) for z in (z0,z1)])
    faces = []
    for i in range(1,n-1):
        faces.extend([[0,i+1,i],[n,n+i,n+i+1]])
    for i in range(n):
        j=(i+1)%n
        faces.extend([[i,j,j+n],[i,j+n,i+n]])
    return points,np.array(faces)


def pipe(radius, wall, height, sides=96):
    phi=np.arange(sides)*2*np.pi/sides
    vertices=np.vstack([np.column_stack([r*np.cos(phi),r*np.sin(phi),np.full(sides,z)])
                        for z,r in [(0,radius),(height,radius),(height,radius-wall),(0,radius-wall)]])
    faces=[]
    for k in range(4):
        for i in range(sides):
            a=k*sides+i
            b=k*sides+(i+1)%sides
            c=(b+sides)%(sides*4)
            d=(a+sides)%(sides*4)
            faces.extend([[a,b,c],[a,c,d]])
    return vertices,np.array(faces)


class Fixture:
    def __init__(self,cfg):
        self.cfg=cfg
        self.kind=kind=cfg['joint']
        length=cfg['length']
        h=length/2
        self.n=int(np.ceil(length/2))
        self.dt=length/self.n/cfg['speed']
        self.s=np.linspace(0,length,self.n+1)
        x=self.s-h
        y=z=np.zeros_like(x)
        normal=np.array([0.,0.,1.])
        tangent=np.array([1.,0.,0.])
        self.solids=[]
        self.planes=[]
        self.ring=None
        def add(name,shape,convex=True):
            pts,faces=shape
            self.solids.append((name,pts,faces))
            if convex:
                a,b,c=pts[faces].transpose(1,0,2)
                normals=unit(np.cross(b-a,c-a))
                normals=np.unique(normals.round(12),axis=0)
                self.planes.append((normals,(pts@normals.T).max(axis=0)))
        def box(name,x0,x1,y0,y1,z0,z1):
            add(name,prism([(x0,y0),(x1,y0),(x1,y1),(x0,y1)],z0,z1))

        if kind=='diagonal':
            a,b=h*.8,h*.6
            add('plate_A',prism([(-a,-b),(a,-b),(a,b)],-7,0))
            add('plate_B',prism([(-a,-b),(a,b),(-a,b)],-7,0))
            tangent=np.array([.8,.6,0])
            x,y=x*.8,x*.6
        elif kind=='butt':
            box('plate_A',-h-8,h+8,-46,0,-7,0)
            box('plate_B',-h-8,h+8,0,46,-7,0)
        elif kind in ('fillet','incline','lap'):
            box('base',-h-8,h+8,-50,42,-7,0)
            if kind=='lap':
                box('top',-h-8,h+8,0,53,0,8)
            else:
                box('web',-h-8,h+8,0,7,0,45)
            normal=unit(np.array([0.,-1.,1.]))
        elif kind=='vertical':
            box('wall_A',-7,52,0,7,-h-5,h+5)
            box('wall_B',-7,0,-52,0,-h-5,h+5)
            normal=unit(np.array([1.,-1.,0.]))
            tangent=np.array([0.,0.,1.])
            x,z=z,x
        elif kind=='ring':
            r=length/(2*np.pi)
            self.ring=(r,4,34)
            d=r+30
            box('base',-d,d,-d,d,-7,0)
            add('tube',pipe(*self.ring),False)
            phi=self.s/r-np.pi/2
            x,y=r*np.cos(phi),r*np.sin(phi)
            normal=unit(np.column_stack((x,y,np.full_like(x,r))))
            tangent=unit(np.column_stack((-y,x,z)))
        else:
            raise ValueError('未知接头类型')
        a=np.deg2rad(30 if kind=='incline' else 0)
        self.rotation=np.array([[np.cos(a),0,-np.sin(a)],[0,1,0],[np.sin(a),0,np.cos(a)]])
        self.root=np.column_stack((x,y,z))@self.rotation.T
        self.normal=np.broadcast_to(normal,self.root.shape)@self.rotation.T
        self.tangent=np.broadcast_to(tangent,self.root.shape)@self.rotation.T
        self.side=np.cross(self.normal,self.tangent)
        self.frame=np.stack((self.tangent,self.side,self.normal),axis=1)
        self.tip=self.root+cfg['gap']*self.normal
        self.mesh=[dict(name=name,vertices=(pts@self.rotation.T).round(6).tolist(),faces=faces.tolist())
                   for name,pts,faces in self.solids]

    def touches(self,tips,axes):
        # Conservative expanded-face test for the envelope samples, not a full robot CCD.
        xyz=tips[:,None,:]+axes[:,None,:]*PROBES[None,:,0:1]
        xyz=xyz@self.rotation
        radius=PROBES[None,:,1]
        hit=np.zeros(len(tips),dtype=bool)
        for normal,bounds in self.planes:
            hit|=((xyz@normal.T-bounds)<=radius[:,:,None]).all(axis=2).any(axis=1)
        if self.ring:
            r,wall,height=self.ring
            radial=np.hypot(xyz[:,:,0],xyz[:,:,1])
            hit|=((radial<=r+radius)&(radial>=r-wall-radius)&
                  (xyz[:,:,2]>=-radius)&(xyz[:,:,2]<=height+radius)).any(axis=1)
        return hit

    def scene(self):
        return dict(mesh=self.mesh,root=self.root.round(5).tolist(),tip=self.tip.round(5).tolist(),
                    axis=self.normal.round(6).tolist(),dt=self.dt,steps=self.n,
                    probes=PROBES.tolist(),config=self.cfg,description=JOINTS[self.kind][1])

    def obj(self):
        out=['# NexArm virtual welding fixture, units mm']
        offset=1
        for item in self.mesh:
            out.append('o '+item['name'])
            for pt in item['vertices']:
                out.append('v '+' '.join(map(str,pt)))
            for face in item['faces']:
                out.append('f '+' '.join(str(i+offset) for i in face))
            offset+=len(item['vertices'])
        for name,array in [('seam',self.root),('reference_tcp',self.tip)]:
            out.append('o '+name)
            for pt in array:
                out.append('v '+' '.join(f'{v:.6f}' for v in pt))
            out.append('l '+' '.join(str(i) for i in range(offset,offset+len(array))))
            offset+=len(array)
        return '\n'.join(out)+'\n'
