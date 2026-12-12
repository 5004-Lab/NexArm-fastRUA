import * as T from './weld-three.js';

const V = (x=0,y=0,z=0) => new T.Vector3(x,y,z);
const up = V(0,0,1);
const vecs = list => list.map(p=>V(...p));
const steel = (color,metalness=.52,roughness=.4) =>
  new T.MeshStandardMaterial({color,metalness,roughness,side:T.DoubleSide});

function torch() {
  const body=new T.Group();
  const cu=steel(0xe79a53,.5,.27), brass=steel(0xe7bb6f,.6,.27);
  const dark=steel(0x23384a,.3), alloy=steel(0xbfcdd7,.68,.28);
  const ring=(z,h,r1,r2,material)=>{
    const mesh=new T.Mesh(new T.CylinderGeometry(r2,r1,h,48),material);
    mesh.rotation.x=Math.PI/2;
    mesh.position.z=z+h/2;
    mesh.castShadow=true;
    body.add(mesh);
  };
  ring(0,4,1.15,1.15,brass);
  ring(4,3,1.5,2.0,alloy);
  ring(7,6,2.5,4.5,cu);
  ring(13,11,4.5,4.5,cu);
  ring(23.9,1,4.5,4.5,dark);
  ring(24.9,4,4.5,4.5,alloy);
  ring(28.9,10,4.5,4.5,dark);
  ring(39,6,4.8,4.8,alloy);
  ring(45,3,4.9,4.9,dark);
  for (const z of [14,16,18]) ring(z,.38,4.54,4.54,brass);
  return body;
}

function polyline(points,color,width,dashed=false) {
  if (!dashed && points.length>1 && width) {
    const curve=new T.CatmullRomCurve3(vecs(points));
    return new T.Mesh(new T.TubeGeometry(curve,Math.max(30,points.length*2),width,8,false),
                      new T.MeshBasicMaterial({color}));
  }
  const geometry=new T.BufferGeometry().setFromPoints(vecs(points));
  const line=new T.Line(geometry,dashed?new T.LineDashedMaterial({color,dashSize:3,gapSize:1.8}):
                                           new T.LineBasicMaterial({color}));
  if (dashed) line.computeLineDistances();
  return line;
}

function discard(group) {
  group.traverse(o=>{o.geometry?.dispose();o.material?.dispose();});
  group.removeFromParent();
}

export function stage(host) {
  const renderer=new T.WebGLRenderer({alpha:true,antialias:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFSoftShadowMap;
  host.replaceChildren(renderer.domElement);
  const camera=new T.OrthographicCamera(-100,100,100,-100,.1,2200);
  camera.up.copy(up);
  const scene=new T.Scene();
  const controls=new T.OrbitControls(camera,renderer.domElement);
  controls.minZoom=.35;
  controls.maxZoom=15;
  const render=()=>renderer.render(scene,camera);
  scene.add(new T.HemisphereLight(0xf6fbff,0xb6c8dd,2));
  const light=new T.DirectionalLight(0xfff6e9,2.6);
  light.position.set(60,-170,265);
  light.castShadow=true;
  Object.assign(light.shadow.camera,{left:-200,right:200,bottom:-200,top:200,near:5,far:750});
  light.shadow.mapSize.set(1024,1024);
  light.shadow.normalBias=.15;
  scene.add(light);
  const rim=new T.DirectionalLight(0xcee9ff,2.1);
  rim.position.set(-150,80,120);
  scene.add(rim);
  const tool=torch();
  scene.add(tool);
  let group,model,path,trace;
  const pointer=polyline([[0,0,0],[1,1,1]],0xca6322,0);
  scene.add(pointer);
  const ball=new T.Mesh(new T.SphereGeometry(1.5,20,12),new T.MeshBasicMaterial({color:0xff792e}));
  scene.add(ball);
  let range=180, mode='iso', center=V();
  function size() {
    const w=host.clientWidth,h=host.clientHeight;
    if (!w||!h) return;
    renderer.setSize(w,h,false);
    const aspect=w/h, half=Math.max(range*.39,range*.61/aspect,61);
    camera.left=-half*aspect;
    camera.right=half*aspect;
    camera.top=half;
    camera.bottom=-half;
    camera.updateProjectionMatrix();
    render();
  }
  function view(direction='iso') {
    mode=direction;
    const dir=direction==='top'?V(0,-.001,1):direction==='front'?V(0,-1,.001):V(.62,-1.14,.86);
    const points=model.mesh.flatMap(m=>vecs(m.vertices));
    for(let i=0;i<model.tip.length;i++) points.push(V(...model.tip[i]).addScaledVector(V(...model.axis[i]),48));
    const bounds=new T.Box3().setFromPoints(points);
    center=bounds.getCenter(V());
    camera.position.copy(center).addScaledVector(dir.normalize(),550);
    camera.zoom=1;
    controls.target.copy(center);
    controls.update();
    camera.updateMatrixWorld();
    const projected=points.map(p=>p.applyMatrix4(camera.matrixWorldInverse));
    const extents=new T.Box3().setFromPoints(projected);
    const screen=extents.getSize(V());
    const shift=extents.getCenter(V());
    const offset=V(shift.x,shift.y,0).applyQuaternion(camera.quaternion);
    controls.target.add(offset);
    camera.position.add(offset);
    range=Math.max(screen.x,screen.y*1.68,135);
    size();
  }
  controls.addEventListener('change',render);
  const observer=new ResizeObserver(size);
  observer.observe(host);
  function load(data) {
    if(group) discard(group);
    model=data;
    group=new T.Group();
    scene.add(group);
    let floor=Infinity;
    data.mesh.forEach(({vertices,faces},i)=>{
      const g=new T.BufferGeometry();
      g.setAttribute('position',new T.Float32BufferAttribute(vertices.flat(),3));
      g.setIndex(faces.flat());
      const flat=g.toNonIndexed();
      g.dispose();
      flat.computeVertexNormals();
      const plate=new T.Mesh(flat,steel(i?0x99b0c7:0xb3c4d2,.32,.43));
      plate.castShadow=plate.receiveShadow=true;
      group.add(plate);
      group.add(new T.LineSegments(new T.EdgesGeometry(flat,10),new T.LineBasicMaterial({color:0x597589})));
      floor=Math.min(floor,...vertices.map(p=>p[2]));
    });
    const grid=new T.GridHelper(900,45,0x97b2c8,0xb6cadb);
    grid.rotation.x=Math.PI/2;
    grid.position.z=floor-.4;
    grid.material.transparent=true;
    grid.material.opacity=.48;
    group.add(grid);
    const ground=new T.Mesh(new T.PlaneGeometry(900,900),new T.ShadowMaterial({opacity:.12}));
    ground.position.z=floor-.3;
    ground.receiveShadow=true;
    group.add(ground);
    group.add(polyline(data.root,0x008f79,1.05),polyline(data.tip,0x1269c4,0,true));
    [0,data.steps].forEach((k,i)=>{
      const joint=new T.Mesh(new T.SphereGeometry(1.9,18,12),new T.MeshBasicMaterial({color:i?0x155682:0x00aa91}));
      joint.position.set(...data.root[k]);
      group.add(joint);
    });
    setTrace(null);
    view(mode);
  }
  let comparisons=[];
  function setTrace(t,others=[]) {
    for (const line of comparisons) discard(line);
    comparisons=others.map(({tcp,color})=>{
      const line=polyline(tcp,color,0);
      group.add(line);
      return line;
    });
    if (path) discard(path);
    trace=t;
    path=null;
    if(t) {
      path=polyline(t.tcp,t.color??0xf3751b,t.radius||0);
      group.add(path);
    }
  }
  function frame(i) {
    const j=trace&&trace.tcp.length!==model.root.length?i+1:i;
    tool.position.set(...(trace?trace.tcp[i]:model.tip[j]));
    tool.quaternion.setFromUnitVectors(up,V(...(trace?trace.axis[i]:model.axis[j])).normalize());
    ball.position.copy(tool.position);
    if (path) path.geometry.setDrawRange(0,trace.radius?Math.floor(path.geometry.index.count*i/(trace.tcp.length-1)/6)*6:i+1);
    for(const line of comparisons) line.geometry.setDrawRange(0,Math.min(i+1,line.geometry.attributes.position.count));
    const pos=pointer.geometry.attributes.position;
    pos.setXYZ(0,...model.root[j]);
    pos.setXYZ(1,...tool.position.toArray());
    pos.needsUpdate=true;
    pointer.frustumCulled=false;
    render();
  }
  function destroy(){
    observer.disconnect();controls.removeEventListener('change',render);controls.dispose();
    discard(scene);renderer.dispose();renderer.domElement.remove();
  }
  return {load,setTrace,frame,view,destroy};
}
