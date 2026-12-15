import * as THREE from 'three';
import {gsap} from 'gsap';
import {ScrollTrigger} from 'gsap/ScrollTrigger';
import Lenis from 'lenis';

export function mountScene(host:HTMLElement,onTicker:(index:number)=>void){
  gsap.registerPlugin(ScrollTrigger);
  const media=matchMedia('(prefers-reduced-motion: reduce)');
  if(media.matches)return ()=>{};
  let renderer:THREE.WebGLRenderer;
  try{renderer=new THREE.WebGLRenderer({alpha:true,antialias:false,powerPreference:'low-power'});}
  catch{return ()=>{};}
  const scene=new THREE.Scene();
  const camera=new THREE.PerspectiveCamera(43,1,.1,100);
  camera.position.z=13;
  const mobile=matchMedia('(max-width:700px), (pointer:coarse)').matches;
  const count=mobile?72:200, segments=72;
  const positions=[], colors=[], offsets=[];
  const lime=new THREE.Color('#caff59'), blue=new THREE.Color('#37c9ff');
  for(let strand=0;strand<count;strand++){
    const index=strand/count, color=lime.clone().lerp(blue,index*.76);
    for(let segment=0;segment<segments;segment++){
      for(const endpoint of [segment,segment+1]){
        positions.push(endpoint/segments,index,0);
        colors.push(color.r,color.g,color.b);
        offsets.push(Math.sin(strand*2.399)*.5+.5);
      }
    }
  }
  const geometry=new THREE.BufferGeometry();
  geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
  geometry.setAttribute('tint',new THREE.Float32BufferAttribute(colors,3));
  geometry.setAttribute('seed',new THREE.Float32BufferAttribute(offsets,1));
  const uniforms={phase:{value:0},spread:{value:1},strength:{value:.25},time:{value:0},pointer:{value:new THREE.Vector2()}};
  const vertex=`
    attribute vec3 tint;
    attribute float seed;
    uniform float phase,spread,time;
    uniform vec2 pointer;
    varying vec3 hue;
    varying float fade;
    void main(){
      float t=position.x, strand=position.y-.5;
      float pinch=.12+pow(abs(t-.45),.85);
      float x=(t-.48)*16.;
      float y=3.6*cos(t*5.1+phase*2.3) + sin(t*7.+phase)*.5;
      y+=strand*spread*6.*pinch + sin(t*15.+seed*8.+time*.65)*(.05+.18*pinch);
      float z=sin(t*6.+phase)*1.5+seed*spread;
      hue=tint;
      fade=smoothstep(0.,.17,t)*(1.-smoothstep(.80,1.,t))*(.45+.55*seed);
      gl_Position=projectionMatrix*modelViewMatrix*vec4(x+pointer.x,y+pointer.y,z,1.);
      gl_PointSize=1.6;
    }`;
  const material=new THREE.ShaderMaterial({uniforms,vertexShader:vertex,fragmentShader:`
    uniform float strength;
    varying vec3 hue;
    varying float fade;
    void main(){gl_FragColor=vec4(hue,fade*strength);}
  `,transparent:true,depthWrite:false,blending:THREE.AdditiveBlending});
  const ribbon=new THREE.LineSegments(geometry,material);
  ribbon.frustumCulled=false;
  scene.add(ribbon);
  const sparksGeometry=new THREE.BufferGeometry();
  const sparkPoints=[],sparkOffsets=[],sparkColors=[];
  for(let i=0;i<(mobile?32:105);i++){
    sparkPoints.push((i*.618)%1,(i*.381)%1,0);
    sparkOffsets.push((i*.213)%1);
    sparkColors.push(.65,1,.42);
  }
  sparksGeometry.setAttribute('position',new THREE.Float32BufferAttribute(sparkPoints,3));
  sparksGeometry.setAttribute('seed',new THREE.Float32BufferAttribute(sparkOffsets,1));
  sparksGeometry.setAttribute('tint',new THREE.Float32BufferAttribute(sparkColors,3));
  const sparkle=new THREE.ShaderMaterial({uniforms,vertexShader:vertex,fragmentShader:`
    varying vec3 hue; varying float fade;
    void main(){gl_FragColor=vec4(hue,fade*.55*(1.-smoothstep(.1,.5,length(gl_PointCoord-.5))));}
  `,transparent:true,depthWrite:false,blending:THREE.AdditiveBlending});
  const points=new THREE.Points(sparksGeometry,sparkle);points.frustumCulled=false;scene.add(points);
  host.append(renderer.domElement);
  const resize=()=>{const {clientWidth:w,clientHeight:h}=host;if(!w||!h)return;renderer.setPixelRatio(Math.min(devicePixelRatio,mobile?1:1.5));renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();};
  const size=new ResizeObserver(resize);size.observe(host);resize();
  const lenis=mobile?null:new Lenis({anchors:true,smoothWheel:true});
  lenis?.on('scroll',ScrollTrigger.update);
  const state={progress:0};
  const context=gsap.context(()=>{
    gsap.to(state,{progress:1,ease:'none',scrollTrigger:{start:0,end:'max',scrub:.8}});
    const chapter=document.querySelector('.ticker-chapter');
    if(chapter&&!mobile)ScrollTrigger.create({trigger:chapter,start:'top top',end:'bottom bottom',onUpdate:({progress})=>onTicker(Math.min(5,Math.floor(progress*6)))});
    for(const heading of document.querySelectorAll('.reveal-words')){
      gsap.fromTo(heading.querySelectorAll('span'),{opacity:.24,y:13},{opacity:1,y:0,stagger:.08,scrollTrigger:{trigger:heading,start:'top 92%',end:'top 55%',scrub:true}});
    }
    gsap.fromTo('.process-progress span',{scaleX:.08},{scaleX:1,ease:'none',scrollTrigger:{trigger:'.method',start:'top 83%',end:'center 54%',scrub:true}});
    for(const counter of document.querySelectorAll<HTMLElement>('[data-count]')){
      const end=Number(counter.dataset.count), unit=counter.dataset.unit??'', value={n:0};
      gsap.to(value,{n:end,duration:.8,scrollTrigger:{trigger:counter,start:'top 93%',once:true},onUpdate:()=>{counter.textContent=Math.round(value.n)+unit;}});
    }
  });
  const target=new THREE.Vector2();
  const move=(e:PointerEvent)=>{target.set((e.clientX/innerWidth-.5)*.55,(.5-e.clientY/innerHeight)*.35);};
  if(!mobile)window.addEventListener('pointermove',move);
  const render=(time:number)=>{
    if(document.hidden||media.matches)return;
    lenis?.raf(time*1000);
    const p=state.progress;
    uniforms.phase.value=p*2.1;
    uniforms.spread.value=1+2.2*Math.sin(Math.PI*p);
    uniforms.strength.value=.22-.125*Math.sin(Math.PI*p*.8);
    uniforms.time.value=time;
    uniforms.pointer.value.lerp(target,.045);
    camera.position.x=p*2.8-.8;
    camera.position.y=.9-p*2;
    camera.rotation.z=-.10+p*.31;
    renderer.render(scene,camera);
  };
  const loss=(e:Event)=>{e.preventDefault();renderer.domElement.hidden=true;gsap.ticker.remove(render);};
  const reduced=()=>{renderer.domElement.hidden=media.matches;if(media.matches){gsap.ticker.remove(render);context.revert();lenis?.destroy();}};
  media.addEventListener('change',reduced);
  renderer.domElement.addEventListener('webglcontextlost',loss);
  gsap.ticker.add(render);
  return ()=>{media.removeEventListener('change',reduced);gsap.ticker.remove(render);context.revert();lenis?.destroy();size.disconnect();window.removeEventListener('pointermove',move);geometry.dispose();sparksGeometry.dispose();material.dispose();sparkle.dispose();renderer.dispose();renderer.domElement.remove();};
}
