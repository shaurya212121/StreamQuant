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
  const count=mobile?12500:43000;
  const geometry=new THREE.BufferGeometry();
  const seeds=Float32Array.from({length:count*3},()=>Math.random());
  geometry.setAttribute('position',new THREE.BufferAttribute(seeds,3));
  const trail=Array.from({length:8},()=>new THREE.Vector3(-500,-500,-100));
  const uniforms={trail:{value:trail},viewport:{value:new THREE.Vector2()},time:{value:0},stage:{value:0},pointer:{value:new THREE.Vector2()},aspect:{value:1},pixel:{value:1}};
  const material=new THREE.ShaderMaterial({
    uniforms,transparent:true,depthWrite:false,blending:THREE.AdditiveBlending,
    vertexShader:`
      uniform float time,stage,aspect,pixel;
      uniform vec2 pointer,viewport;
      uniform vec3 trail[8];
      varying vec3 lightColor;
      void main(){
        float u=position.x,v=position.y,w=position.z;
        float a=u*6.2831853+time*.14;
        float f=v*6.2831853;
        float r=2.65+.33*cos(a*9.-time*.65)+.14*sin(3.*a+time)+
          (.49+.2*sin(5.*a+time))*cos(f)+.22*(w-.5);
        vec3 ring=vec3(r*cos(a),r*sin(a),.76*sin(f)+.54*sin(4.*a-time*.6));
        float k=floor(u*23.);
        float h=.28+.63*abs(sin(k*3.7));
        vec3 candles=vec3((k-11.)*.39+(w-.5)*(v<.3?.02:.24),
          sin(k*.62)*.65+(k-11.)*.15+(v<.3?(v/.3-.5)*(h+1.):((v-.3)/.7-.5)*h),.28*sin(f));
        float level=floor(v*4.);
        float branches=exp2(level+1.);
        float j=floor(w*branches);
        float start=(floor(j*.5)+.5)*2./branches;
        vec3 tree=vec3(9.*(mix(start,(j+.5)/branches,u)-.5),2.8-1.4*(level+u),.48*sin(j*2.));
        tree.xy+=.07*vec2(sin(f*31.),cos(f*22.));
        float x=(u-.5)*14.;
        vec3 wave=vec3(x,1.4*sin(.85*x+time*.6+step(.5,v)*2.7)+.44*cos(f*2.+x)+.16*w,1.4*sin(f));
        float t=smoothstep(0.,1.,fract(stage));
        vec3 p=stage<1.?mix(ring,candles,t):stage<2.?mix(candles,tree,t):
          stage<3.?mix(tree,wave,t):mix(wave,ring*.48,t);
        float scatter=sin(t*3.141593);
        p+=scatter*vec3(sin(241.*v+time),cos(177.*w-time),sin(217.*u))*1.35;
        // Stable per-grain speeds keep the drift continuous during scroll reversals.
        float seed=fract(91.7*u+37.3*v+71.9*w);
        float clock=time*(.38+.76*seed);
        vec3 drift=vec3(sin(clock+97.*v),cos(.79*clock+79.*w),sin(.62*clock+83.*u));
        float dust=smoothstep(.86,1.,seed);
        p+=drift*(.085+1.65*dust);
        float hero=1.-smoothstep(0.,1.,stage);
        float tilt=.16*sin(time*.45)+pointer.x;
        p.xz=mat2(cos(tilt),-sin(tilt),sin(tilt),cos(tilt))*p.xz;
        p.y+=pointer.y*p.z;
        p*=min(1.,aspect*1.13)*mix(1.,aspect<1.12?.54:1.,hero);
        p.xy+=hero*(aspect<1.12?vec2(0.,1.12):vec2(2.35*aspect,0.));
        // A sparse, deeper layer drifts upward and fades before wrapping.
        bool ambient=seed>.985;
        float life=fract(v+time*(.022+.035*w));
        if(ambient){
          p=vec3((u-.5)*11.*aspect+.42*drift.x,(life-.5)*12.,(w-.5)*4.);
          p.xy+=pointer*p.z*.4;
        }
        gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);
        // Measure distance in CSS pixels so depth and device scale do not offset the cursor.
        vec2 screen=(gl_Position.xy/gl_Position.w)*.5*viewport+.5*viewport;
        float force=0.;
        vec2 away=vec2(0.);
        for(int i=0;i<8;i++){
          float age=time-trail[i].z;
          if(age<0. || age>.68) continue;
          vec2 delta=screen-trail[i].xy;
          float dist=length(delta);
          float influence=(1.-smoothstep(0.,94.,dist))*(1.-smoothstep(.02,.68,age));
          if(influence>force){
            force=influence;
            away=delta/max(1.,dist);
          }
        }
        vec2 kick=away*(43.+56.*seed)+drift.xy*31.;
        gl_Position.xy+=kick*force*2.*gl_Position.w/viewport;
        gl_PointSize=pixel*(1.1+1.65*w);
        lightColor=mix(vec3(.12,.73,.48),vec3(.76,1.,.91),.5+.5*sin(3.*a+time))*
          (.13+.58*w*w)*mix(.45,1.,hero)*(1.-.52*scatter);
        lightColor*=.84+.16*sin(clock*2.+u*125.);
        float helix=1.-smoothstep(.1,.67,abs(stage-3.));
        lightColor*=1.+1.05*helix+.45*force;
        gl_PointSize*=1.+.18*helix;
        if(ambient){
          gl_PointSize=pixel*(1.4+2.3*w);
          lightColor=vec3(.44,.86,.7)*(.12+.39*w)*sin(life*3.141593);
        }
      }`,
    fragmentShader:`
      varying vec3 lightColor;
      void main(){
        float d=length(gl_PointCoord-.5);
        gl_FragColor=vec4(lightColor,1.-smoothstep(.04,.5,d));
      }`
  });
  const particles=new THREE.Points(geometry,material);
  particles.frustumCulled=false;
  scene.add(particles);
  host.append(renderer.domElement);
  const resize=()=>{const {clientWidth:w,clientHeight:h}=host;if(!w||!h)return;renderer.setPixelRatio(Math.min(devicePixelRatio,mobile?1:1.5));renderer.setSize(w,h,false);camera.aspect=w/h;uniforms.viewport.value.set(w,h);uniforms.aspect.value=w/h;uniforms.pixel.value=renderer.getPixelRatio();camera.updateProjectionMatrix();};
  const size=new ResizeObserver(resize);size.observe(host);resize();
  const lenis=mobile?null:new Lenis({anchors:true,smoothWheel:true});
  lenis?.on('scroll',ScrollTrigger.update);
  const state={progress:0};
  const context=gsap.context(()=>{
    const timeline=gsap.timeline({scrollTrigger:{start:0,end:'max',scrub:.55}});
    timeline.to(state,{progress:1,duration:20,ease:'none'})
      .to(state,{progress:2,duration:36,ease:'none'})
      .to(state,{progress:3,duration:23,ease:'none'})
      .to(state,{progress:4,duration:21,ease:'none'});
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
  let lastSample=-1;
  const move=(e:PointerEvent)=>{
    if(e.pointerType==='touch'||media.matches)return;
    const bounds=host.getBoundingClientRect();
    const x=e.clientX-bounds.left,y=bounds.bottom-e.clientY;
    if(!mobile)target.set((x/bounds.width-.5)*.55,(y/bounds.height-.5)*.35);
    const now=uniforms.time.value;
    if(now-lastSample>.045){
      trail.unshift(trail.pop()!);
      lastSample=now;
    }
    trail[0].set(x,y,now);
  };
  window.addEventListener('pointermove',move);
  const render=(time:number)=>{
    if(document.hidden||media.matches)return;
    lenis?.raf(time*1000);
    uniforms.stage.value=state.progress;
    uniforms.time.value=time;
    uniforms.pointer.value.lerp(target,.045);
    renderer.render(scene,camera);
  };
  const loss=(e:Event)=>{e.preventDefault();renderer.domElement.hidden=true;gsap.ticker.remove(render);};
  const reduced=()=>{renderer.domElement.hidden=media.matches;if(media.matches){gsap.ticker.remove(render);context.revert();lenis?.destroy();}};
  media.addEventListener('change',reduced);
  renderer.domElement.addEventListener('webglcontextlost',loss);
  gsap.ticker.add(render);
  return ()=>{media.removeEventListener('change',reduced);gsap.ticker.remove(render);context.revert();lenis?.destroy();size.disconnect();window.removeEventListener('pointermove',move);geometry.dispose();material.dispose();renderer.dispose();renderer.domElement.remove();};
}
