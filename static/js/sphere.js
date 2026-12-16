/* Self-attention on a sphere: the ODE of Geshkovski, Letrouit, Polyanskiy and Rigollet (2023),
   https://arxiv.org/abs/2312.10794, plus a little noise (temperature 0.0006) and a slow respawn of tokens. */
{
const $=s=>document.querySelector(s);
const hero=$('#hero'),cv=$('#gl'),intro=$('#intro'),cap=$('#cap'),newb=$('#newb'),bs=$('#beta'),bv=$('#bval');
const RL=$('#r-l'),RT=$('#r-t'),RS=$('#r-s'),RH=$('#r-h'),RK=$('#r-k'),CN=$('#c-n');
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
const QS=new URLSearchParams(location.search);
let dead=false;
const fail=e=>{dead=true;if(e)console.error('[sphere]',e);hero.classList.add('nogl');hero.style.minHeight='';};
let gl=null;
try{gl=cv.getContext('webgl2',{antialias:false,alpha:false,depth:false,stencil:false,premultipliedAlpha:false,powerPreference:'high-performance'});}catch(e){}
if(!gl)fail();else if(!gl.getExtension('EXT_color_buffer_float'))fail('EXT_color_buffer_float is not available');else{try{boot();}catch(e){fail(e);}}

function boot(){
const TAU=Math.PI*2,HN=16,SEG=20,V='#version 300 es\n',PR='precision highp float;precision highp int;precision highp sampler2D;\n';
const COM=`uniform mat3 uRot;uniform vec4 uCam;uniform vec2 uRes;
ivec2 tid(int i,int tw){return ivec2(i-(i/tw)*tw,i/tw);}
vec4 proj(vec3 p,out float fr){vec3 q=uRot*p;fr=q.z;float k=uCam.w/(uCam.w-q.z);vec2 s=uCam.xy+vec2(q.x,-q.y)*uCam.z*k;return vec4(s.x/uRes.x*2.0-1.0,1.0-s.y/uRes.y*2.0,0.0,1.0);}
vec3 pal(float t){t=fract(t);vec3 a=vec3(0.42,0.52,1.0),b=vec3(0.80,0.46,0.98),c=vec3(1.0,0.48,0.38),d=vec3(1.0,0.78,0.42);if(t<0.25)return mix(a,b,t*4.0);if(t<0.5)return mix(b,c,t*4.0-1.0);if(t<0.75)return mix(c,d,t*4.0-2.0);return mix(d,a,t*4.0-3.0);}
`;
const VQ=V+'layout(location=0) in vec2 aPos;out vec2 vUv;void main(){vUv=aPos*0.5+0.5;gl_Position=vec4(aPos,0.0,1.0);}';
const FUPD=V+PR+`uniform sampler2D uX,uTo;uniform int uN,uTW;uniform float uBeta,uDt,uMix,uT,uFrame,uResp;uniform vec4 uQ,uHue;
layout(location=0) out vec4 o0;layout(location=1) out vec4 o1;
uint hsh(uint x){x^=x>>16u;x*=0x7feb352du;x^=x>>15u;x*=0x846ca68bu;x^=x>>16u;return x;}
float rnd(inout uint s){s=hsh(s);return float(s>>8u)*(1.0/16777216.0);}
vec2 gs(inout uint s){float u=max(rnd(s),1e-7);float v=rnd(s);return sqrt(-2.0*log(u))*vec2(cos(6.2831853*v),sin(6.2831853*v));}
float hueAt(vec3 p){return uHue.x+0.55*(sin(1.6*p.x+uHue.y)+sin(1.9*p.y+uHue.z)+sin(2.2*p.z+uHue.w))/3.0;}
void main(){ivec2 ij=ivec2(gl_FragCoord.xy);vec4 s=texelFetch(uX,ij,0);vec3 x=s.xyz;
if(uMix>0.0){vec4 t=texelFetch(uTo,ij,0);o0=vec4(normalize(mix(x,t.xyz,uMix)+vec3(1e-6,0.0,0.0)),t.w);o1=vec4(0.0);return;}
uint sd=hsh(uint(ij.x)+uint(ij.y)*4099u+uint(uFrame)*2654435761u);
if(rnd(sd)<uResp){float y=2.0*rnd(sd)-1.0;float f=6.2831853*rnd(sd);float r=sqrt(max(0.0,1.0-y*y));vec3 p=vec3(r*cos(f),y,r*sin(f));o0=vec4(p,hueAt(p));o1=vec4(-1.0,0.0,0.0,1.0);return;}
float Z=0.0,SE=0.0;vec3 m=vec3(0.0);
for(int j=0;j<uN;j++){vec3 y=texelFetch(uX,ivec2(j-(j/uTW)*uTW,j/uTW),0).xyz;float e=uBeta*(dot(x,y)-1.0);float w=exp(e);Z+=w;m+=w*y;SE+=w*e;}
float H=log(Z)-SE/Z;
if(uQ.w>0.0){float w=uQ.w*exp(uBeta*(dot(x,uQ.xyz)-1.0));Z+=w;m+=w*uQ.xyz;}
m/=Z;vec3 v=m-dot(x,m)*x;
vec3 g=vec3(gs(sd),gs(sd).x);g-=dot(g,x)*x;
o0=vec4(normalize(x+uDt*v+sqrt(2.0*uT*uDt)*g),s.w);o1=vec4(H,length(v),0.0,1.0);}`;
const FCOPY=V+PR+'uniform sampler2D uX;uniform int uOff;out vec4 o;void main(){ivec2 ij=ivec2(gl_FragCoord.xy);ij.y-=uOff;o=texelFetch(uX,ij,0);}';
const VGLOBE=V+PR+COM+`uniform sampler2D uX;uniform int uTW,uS,uStride;uniform float uL,uBV,uDpr;out vec3 vC;
void main(){float i=float(gl_VertexID);float y=1.0-2.0*(i+0.5)/uL;float r=sqrt(max(0.0,1.0-y*y));float a=6.28318530718*fract(i*0.38196601125);vec3 p=vec3(r*cos(a),y,r*sin(a));
float f=0.0;for(int k=0;k<uS;k++){vec3 t=texelFetch(uX,tid(k*uStride,uTW),0).xyz;f+=exp(uBV*(dot(p,t)-1.0));}
float rho=f*2.0*uBV/float(uS);float fr;gl_Position=proj(p,fr);
float front=smoothstep(-0.35,0.95,fr);float g=smoothstep(1.5,7.0,rho);
gl_PointSize=uDpr*(1.1+3.1*g)*mix(0.75,1.0,front);
vC=mix(vec3(0.46,0.55,0.80)*0.3,vec3(1.0,0.86,0.68)*0.8,g)*mix(0.16,1.0,front*front);}`;
const VTOK=V+PR+COM+`uniform sampler2D uX;uniform int uTW;uniform float uDpr,uTI;out vec3 vC;
void main(){vec4 s=texelFetch(uX,tid(gl_VertexID,uTW),0);float fr;gl_Position=proj(s.xyz,fr);float front=smoothstep(-0.5,0.9,fr);
gl_PointSize=uDpr*mix(1.4,2.6,front);vC=pal(s.w)*mix(0.2,1.0,front)*uTI;}`;
const VTRAIL=V+PR+COM+`uniform sampler2D uX,uHist;uniform int uTW,uTH,uHN,uHead;uniform float uTrI;out vec3 vC;
void main(){int id=gl_VertexID;int sg=id/2;int e=id-sg*2;int n1=uHN-1;int i=sg/n1;int k=sg-i*n1+e;int sl=uHead-k;if(sl<0)sl+=uHN;
int so=e==0?sl-1:sl+1;if(so<0)so+=uHN;if(so>=uHN)so-=uHN;
ivec2 c=tid(i,uTW);vec3 p=texelFetch(uHist,ivec2(c.x,c.y+sl*uTH),0).xyz;vec3 po=texelFetch(uHist,ivec2(c.x,c.y+so*uTH),0).xyz;float fr;gl_Position=proj(p,fr);
float front=smoothstep(-0.5,0.9,fr);float fd=1.0-float(k)/float(n1);float ok=distance(p,po)<0.22?1.0:0.0;
vC=pal(texelFetch(uX,c,0).w)*fd*fd*mix(0.15,1.0,front)*uTrI*ok;}`;
const VARC=V+PR+COM+`uniform sampler2D uX;uniform int uTW,uS,uStride,uSeg;uniform vec4 uQ;uniform float uBeta,uAI;out vec3 vC;
void main(){int id=gl_VertexID;int sg=id/2;int e=id-sg*2;int a=sg/uSeg;int s=sg-a*uSeg+e;
vec3 q=uQ.xyz;vec3 y=texelFetch(uX,tid(a*uStride,uTW),0).xyz;
float cm=-1.0;for(int k=0;k<uS;k++){cm=max(cm,dot(q,texelFetch(uX,tid(k*uStride,uTW),0).xyz));}
float w=exp(uBeta*(dot(q,y)-cm));float t=float(s)/float(uSeg);float th=acos(clamp(dot(q,y),-1.0,1.0));
vec3 p=th<0.001?y:(sin((1.0-t)*th)*q+sin(t*th)*y)/sin(th);
p*=1.0+(0.015+0.07*th/3.14159)*sin(3.14159*t);
float fr;gl_Position=proj(p,fr);float front=smoothstep(-0.6,0.9,fr);
vC=mix(vec3(0.80,0.92,1.0),pal(texelFetch(uX,tid(a*uStride,uTW),0).w),t)*pow(w,0.6)*(1.0-0.55*t)*mix(0.2,1.0,front)*uAI*uQ.w;}`;
const FDOT=V+'precision highp float;in vec3 vC;out vec4 o;void main(){vec2 p=gl_PointCoord*2.0-1.0;float r=length(p);float a=1.0-smoothstep(0.62,1.0,r);if(a<=0.0)discard;o=vec4(vC*a,1.0);}';
const FSOFT=V+'precision highp float;in vec3 vC;out vec4 o;void main(){vec2 p=gl_PointCoord*2.0-1.0;float r=dot(p,p);if(r>1.0)discard;o=vec4(vC*exp(-3.2*r),1.0);}';
const FLINE=V+'precision highp float;in vec3 vC;out vec4 o;void main(){o=vec4(vC,1.0);}';
const FDN=V+`precision highp float;uniform sampler2D uTex;uniform vec2 uTexel;uniform float uClamp;in vec2 vUv;out vec4 o;
vec4 tx(vec2 d){return min(texture(uTex,vUv+uTexel*d),vec4(uClamp));}
void main(){o=(tx(vec2(0.0))*4.0+tx(vec2(-1.0,-1.0))+tx(vec2(1.0,-1.0))+tx(vec2(-1.0,1.0))+tx(vec2(1.0,1.0)))/8.0;}`;
const FUP=V+`precision highp float;uniform sampler2D uTex;uniform vec2 uTexel;in vec2 vUv;out vec4 o;
vec4 tx(vec2 d){return texture(uTex,vUv+uTexel*d);}
void main(){o=(tx(vec2(-2.0,0.0))+tx(vec2(2.0,0.0))+tx(vec2(0.0,-2.0))+tx(vec2(0.0,2.0))+2.0*(tx(vec2(-1.0,1.0))+tx(vec2(1.0,1.0))+tx(vec2(-1.0,-1.0))+tx(vec2(1.0,-1.0))))/12.0;}`;
const FCOMP=V+`precision highp float;uniform sampler2D uHdr,uBloom;uniform float uBloomI,uExpo,uTime;uniform vec4 uCam;uniform vec2 uRes;in vec2 vUv;out vec4 o;
float h12(vec2 p){vec3 q=fract(vec3(p.xyx)*0.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
void main(){vec3 c=texture(uHdr,vUv).rgb+texture(uBloom,vUv).rgb*uBloomI;
vec2 px=vec2(vUv.x*uRes.x,(1.0-vUv.y)*uRes.y);float d=length(px-uCam.xy)/uCam.z;
c+=vec3(0.10,0.13,0.26)*exp(-d*d*1.1)*0.2;
c=vec3(1.0)-exp(-c*uExpo);
vec2 q=vUv-0.5;c*=1.0-dot(q,q)*0.5;
c+=vec3(0.006,0.007,0.012)+(h12(gl_FragCoord.xy+fract(uTime*7.31)*113.0)-0.5)/170.0;o=vec4(c,1.0);}`;

const sh=(t,src)=>{const s=gl.createShader(t);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(s));return s;};
const prog=(vs,fs)=>{const p=gl.createProgram();gl.attachShader(p,sh(gl.VERTEX_SHADER,vs));gl.attachShader(p,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(p));const u={},n=gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);for(let i=0;i<n;i++){const a=gl.getActiveUniform(p,i);u[a.name]=gl.getUniformLocation(p,a.name);}return{p,u};};
const pUpd=prog(VQ,FUPD),pCopy=prog(VQ,FCOPY),pGlobe=prog(VGLOBE,FDOT),pTok=prog(VTOK,FSOFT),pTrail=prog(VTRAIL,FLINE),pArc=prog(VARC,FLINE),pDown=prog(VQ,FDN),pUp=prog(VQ,FUP),pComp=prog(VQ,FCOMP);

const fsv=gl.createVertexArray();gl.bindVertexArray(fsv);
const fsb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,fsb);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);
gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,2,gl.FLOAT,false,0,0);gl.bindVertexArray(null);gl.bindBuffer(gl.ARRAY_BUFFER,null);
const ev=gl.createVertexArray();
const quad=()=>{gl.bindVertexArray(fsv);gl.drawArrays(gl.TRIANGLES,0,3);};

const tgt=(w,h)=>{const t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA16F,w,h,0,gl.RGBA,gl.HALF_FLOAT,null);const f=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,f);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,t,0);if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw new Error('render target incomplete');gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.bindTexture(gl.TEXTURE_2D,null);return{t,f,w,h};};
const free=t=>{if(t){gl.deleteTexture(t.t);gl.deleteFramebuffer(t.f);}};
const ftex=(w,h,data)=>{const t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,w,h,0,gl.RGBA,gl.FLOAT,data||null);gl.bindTexture(gl.TEXTURE_2D,null);return t;};
const mkFB=ts=>{const f=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,f);ts.forEach((t,i)=>gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0+i,gl.TEXTURE_2D,t,0));if(ts.length>1)gl.drawBuffers(ts.map((_,i)=>gl.COLOR_ATTACHMENT0+i));const ok=gl.checkFramebufferStatus(gl.FRAMEBUFFER)===gl.FRAMEBUFFER_COMPLETE;gl.bindFramebuffer(gl.FRAMEBUFFER,null);if(!ok)throw new Error('float framebuffer incomplete');return f;};

let dpr=Math.min(2,window.devicePixelRatio||1),W=1,H=1,Wd=0,Hd=0,hdr=null,blm=[],cx=0,cy=0,R=1,L=12000;
let S=null,fence=null,layers=0,trans=0,T=0,last=0,fps=60,fc=0,vis=true,beta=12,userBeta=false,lastSeq=0,lastAct=-99,Hm=-1;
let yaw=0.6,pitch=0.38,yawV=0,pitchV=0,perfT=0,perfN=0,downs=0,histT=0;
const ptr={x:0,y:0,in:false},par={x:0,y:0},drag={on:false,x:0,y:0,t:0,moved:0},Q={x:0,y:0,z:1,a:0};

/* Layout. Laptop: intro left, sphere right. Phone: sphere on top, caption and intro under it; the hero grows to fit the intro,
   and its layout reads only the width and the window height, so growing it never moves anything. */
const size=force=>{const r=hero.getBoundingClientRect();const w=Math.max(1,r.width),h=Math.max(1,r.height);W=w;H=h;
const narrow=W<760||W/H<1.05,gut=Math.max(0.05*W,16);hero.classList.toggle('narrow',narrow);
if(narrow){const vh=window.innerHeight||H;R=Math.min(W*0.43,vh*0.26);cx=W/2;cy=R*1.04+64;cap.style.width=(W-2*gut)+'px';}
else{cx=W*0.69;cy=H*0.46;R=Math.min(H*0.37,W*0.25);cap.style.width=Math.round(Math.min(2*R*0.95,460))+'px';const ch=cap.offsetHeight||48;R=Math.min(R,(H-76-ch-16-cy)/1.04);cap.style.width=Math.round(Math.min(2*R*0.95,460))+'px';}
const ch=cap.offsetHeight||48,capTop=cy+R*1.04+14;
cap.style.top=Math.round(capTop)+'px';cap.style.left=Math.round(cx-cap.offsetWidth/2)+'px';
intro.style.top=narrow?Math.round(capTop+ch+22)+'px':'';
hero.style.minHeight=narrow?Math.round(capTop+ch+22+intro.offsetHeight+48)+'px':'';
const r2=hero.getBoundingClientRect();W=Math.max(1,r2.width);H=Math.max(1,r2.height);
const wd=Math.max(1,Math.round(W*dpr)),hd=Math.max(1,Math.round(H*dpr));
L=Math.round(Math.max(5000,Math.min(30000,TAU*R*R/42)));
if(!force&&hdr&&wd===Wd&&hd===Hd)return false;
Wd=wd;Hd=hd;cv.width=Wd;cv.height=Hd;free(hdr);blm.forEach(free);blm=[];hdr=tgt(Wd,Hd);let a=Wd,b=Hd;for(let i=0;i<5;i++){a=Math.max(1,a>>1);b=Math.max(1,b>>1);blm.push(tgt(a,b));}return true;};

let hue=[0,0,0,0];
const seedData=N=>{const a=new Float32Array(N*4),o=Math.random(),p1=Math.random()*TAU,p2=Math.random()*TAU,p3=Math.random()*TAU;hue=[o,p1,p2,p3];
for(let i=0;i<N;i++){const y=2*Math.random()-1,f=Math.random()*TAU,r=Math.sqrt(1-y*y),x=r*Math.cos(f),z=r*Math.sin(f);a[i*4]=x;a[i*4+1]=y;a[i*4+2]=z;a[i*4+3]=o+0.55*(Math.sin(1.6*x+p1)+Math.sin(1.9*y+p2)+Math.sin(2.2*z+p3))/3;}return a;};
const copyHist=k=>{gl.bindFramebuffer(gl.FRAMEBUFFER,S.fbH);gl.viewport(0,k*S.TH,S.TW,S.TH);gl.useProgram(pCopy.p);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,S.X[S.cur]);gl.uniform1i(pCopy.u.uX,0);gl.uniform1i(pCopy.u.uOff,k*S.TH);quad();gl.bindFramebuffer(gl.FRAMEBUFFER,null);};
const mkSim=N=>{
if(S){[...S.X,...S.ST,S.TO,S.HI].forEach(t=>gl.deleteTexture(t));[...S.fbX,...S.fbR,S.fbH].forEach(f=>gl.deleteFramebuffer(f));gl.deleteBuffer(S.pbo);}
if(fence){gl.deleteSync(fence);fence=null;}
const TW=Math.min(64,N),TH=N/TW,d=seedData(N);
const X=[ftex(TW,TH,d),ftex(TW,TH,d)],ST=[ftex(TW,TH),ftex(TW,TH)],TO=ftex(TW,TH,d),HI=ftex(TW,TH*HN);
const fbX=[mkFB([X[0],ST[0]]),mkFB([X[1],ST[1]])],fbR=[mkFB([ST[0]]),mkFB([ST[1]])],fbH=mkFB([HI]);
const pbo=gl.createBuffer();gl.bindBuffer(gl.PIXEL_PACK_BUFFER,pbo);gl.bufferData(gl.PIXEL_PACK_BUFFER,N*16,gl.STREAM_READ);gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);
S={N,TW,TH,X,ST,TO,HI,fbX,fbR,fbH,pbo,buf:new Float32Array(N*4),cur:0,head:0,sub:Math.min(256,N),stride:Math.max(1,Math.floor(N/256))};
for(let k=0;k<HN;k++)copyHist(k);
layers=0;trans=0;Hm=-1;lastSeq=T;
CN.textContent=N.toLocaleString('en-US');RT.textContent=N.toLocaleString('en-US');};
const newSeq=()=>{const d=seedData(S.N);gl.bindTexture(gl.TEXTURE_2D,S.TO);gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,S.TW,S.TH,gl.RGBA,gl.FLOAT,d);gl.bindTexture(gl.TEXTURE_2D,null);trans=reduce?0.02:1.6;layers=0;lastSeq=T;Hm=-1;};

const step=(h,mix)=>{const n=1-S.cur;gl.bindFramebuffer(gl.FRAMEBUFFER,S.fbX[n]);gl.viewport(0,0,S.TW,S.TH);gl.useProgram(pUpd.p);const u=pUpd.u;
gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,S.TO);gl.uniform1i(u.uTo,1);
gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,S.X[S.cur]);gl.uniform1i(u.uX,0);
gl.uniform1i(u.uN,S.N);gl.uniform1i(u.uTW,S.TW);gl.uniform1f(u.uBeta,beta);gl.uniform1f(u.uDt,h);gl.uniform1f(u.uMix,mix);gl.uniform4f(u.uQ,Q.x,Q.y,Q.z,Q.a*0.05*S.N);
gl.uniform1f(u.uT,reduce?0:0.0006);gl.uniform1f(u.uFrame,fc%8000000);gl.uniform1f(u.uResp,h>0&&!reduce?0.0015*h/0.0267:0);gl.uniform4f(u.uHue,hue[0],hue[1],hue[2],hue[3]);
quad();S.cur=n;gl.bindFramebuffer(gl.FRAMEBUFFER,null);};
const askStats=()=>{if(fence||trans>0)return;gl.bindFramebuffer(gl.READ_FRAMEBUFFER,S.fbR[S.cur]);gl.bindBuffer(gl.PIXEL_PACK_BUFFER,S.pbo);gl.readPixels(0,0,S.TW,S.TH,gl.RGBA,gl.FLOAT,0);gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);gl.bindFramebuffer(gl.READ_FRAMEBUFFER,null);fence=gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE,0);gl.flush();};
const pollStats=()=>{if(!fence||gl.getSyncParameter(fence,gl.SYNC_STATUS)!==gl.SIGNALED)return;gl.deleteSync(fence);fence=null;gl.bindBuffer(gl.PIXEL_PACK_BUFFER,S.pbo);gl.getBufferSubData(gl.PIXEL_PACK_BUFFER,0,S.buf);gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);if(trans>0)return;let h=0,n=0;for(let i=0;i<S.N;i++){const v=S.buf[i*4];if(v>0){h+=v;n++;}}if(n)Hm=h/n;};

const mkRot=(y,p)=>{const a=Math.cos(y),b=Math.sin(y),c=Math.cos(p),d=Math.sin(p);return new Float32Array([a,d*b,-c*b,0,c,d,b,-d*a,c*a]);};
const overSphere=()=>Math.hypot(ptr.x-cx,ptr.y-cy)<R;

const render=rot=>{
gl.bindFramebuffer(gl.FRAMEBUFFER,hdr.f);gl.viewport(0,0,Wd,Hd);gl.clearColor(0,0,0,1);gl.clear(gl.COLOR_BUFFER_BIT);
gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE);gl.bindVertexArray(ev);
const cam=[cx*dpr,cy*dpr,R*dpr,4.0],k=Math.sqrt(1024/S.N);
const setC=p=>{gl.useProgram(p.p);gl.uniformMatrix3fv(p.u.uRot,false,rot);gl.uniform4f(p.u.uCam,cam[0],cam[1],cam[2],cam[3]);gl.uniform2f(p.u.uRes,Wd,Hd);return p.u;};
gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,S.HI);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,S.X[S.cur]);
let u=setC(pGlobe);gl.uniform1i(u.uX,0);gl.uniform1i(u.uTW,S.TW);gl.uniform1i(u.uS,S.sub);gl.uniform1i(u.uStride,S.stride);gl.uniform1f(u.uL,L);gl.uniform1f(u.uBV,Math.max(24,beta*2));gl.uniform1f(u.uDpr,dpr);gl.drawArrays(gl.POINTS,0,L);
u=setC(pTrail);gl.uniform1i(u.uX,0);gl.uniform1i(u.uHist,1);gl.uniform1i(u.uTW,S.TW);gl.uniform1i(u.uTH,S.TH);gl.uniform1i(u.uHN,HN);gl.uniform1i(u.uHead,S.head);gl.uniform1f(u.uTrI,0.32*k);gl.drawArrays(gl.LINES,0,S.N*(HN-1)*2);
u=setC(pTok);gl.uniform1i(u.uX,0);gl.uniform1i(u.uTW,S.TW);gl.uniform1f(u.uDpr,dpr);gl.uniform1f(u.uTI,0.9*k);gl.drawArrays(gl.POINTS,0,S.N);
if(Q.a>0.01){u=setC(pArc);gl.uniform1i(u.uX,0);gl.uniform1i(u.uTW,S.TW);gl.uniform1i(u.uS,S.sub);gl.uniform1i(u.uStride,S.stride);gl.uniform1i(u.uSeg,SEG);gl.uniform4f(u.uQ,Q.x,Q.y,Q.z,Q.a);gl.uniform1f(u.uBeta,beta);gl.uniform1f(u.uAI,0.55);gl.drawArrays(gl.LINES,0,S.sub*SEG*2);}
gl.disable(gl.BLEND);gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,null);gl.activeTexture(gl.TEXTURE0);
gl.useProgram(pDown.p);gl.uniform1i(pDown.u.uTex,0);let src=hdr;
blm.forEach((t,i)=>{gl.bindFramebuffer(gl.FRAMEBUFFER,t.f);gl.viewport(0,0,t.w,t.h);gl.bindTexture(gl.TEXTURE_2D,src.t);gl.uniform2f(pDown.u.uTexel,1/src.w,1/src.h);gl.uniform1f(pDown.u.uClamp,i?1e4:3.0);quad();src=t;});
gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE);gl.useProgram(pUp.p);gl.uniform1i(pUp.u.uTex,0);
for(let i=blm.length-1;i>0;i--){const s=blm[i],t=blm[i-1];gl.bindFramebuffer(gl.FRAMEBUFFER,t.f);gl.viewport(0,0,t.w,t.h);gl.bindTexture(gl.TEXTURE_2D,s.t);gl.uniform2f(pUp.u.uTexel,1/s.w,1/s.h);quad();}
gl.disable(gl.BLEND);
gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,Wd,Hd);gl.useProgram(pComp.p);u=pComp.u;
gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,blm[0].t);gl.uniform1i(u.uBloom,1);
gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,hdr.t);gl.uniform1i(u.uHdr,0);
gl.uniform1f(u.uBloomI,0.7);gl.uniform1f(u.uExpo,1.0);gl.uniform1f(u.uTime,T);gl.uniform4f(u.uCam,cam[0],cam[1],cam[2],cam[3]);gl.uniform2f(u.uRes,Wd,Hd);quad();
gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,null);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,null);};

const big=x=>x>=1e9?(x/1e9).toFixed(2)+' B':x>=1e6?(x/1e6).toFixed(1)+' M':Math.round(x/1e3)+' K';
const frame=(dt,raw)=>{
T+=dt;fc++;fps+=(1/Math.max(raw,1e-3)-fps)*0.05;
if(!drag.on){yaw+=(reduce?0:0.07)*dt+yawV*dt;pitch=Math.max(-1.1,Math.min(1.1,pitch+pitchV*dt));const f=Math.pow(0.04,dt);yawV*=f;pitchV*=f;}
const tx=ptr.in?ptr.x/W-0.5:0,ty=ptr.in?ptr.y/H-0.5:0;par.x+=(tx-par.x)*Math.min(1,dt*3);par.y+=(ty-par.y)*Math.min(1,dt*3);
const rot=mkRot(yaw+par.x*0.15,pitch+par.y*0.1);
let hit=false;
if(ptr.in&&!drag.on){const a=(ptr.x-cx)/R,b=-(ptr.y-cy)/R,D=4,c=(a*a+b*b)/(D*D),disc=1-c*(D*D-1);
if(disc>=0){const Z=(c*D+Math.sqrt(disc))/(c+1),X=a*(D-Z)/D,Y=b*(D-Z)/D;Q.x=rot[0]*X+rot[1]*Y+rot[2]*Z;Q.y=rot[3]*X+rot[4]*Y+rot[5]*Z;Q.z=rot[6]*X+rot[7]*Y+rot[8]*Z;hit=true;}}
Q.a+=((hit&&!reduce?1:0)-Q.a)*Math.min(1,dt*7);
if(trans>0){trans-=dt;step(0,1-Math.pow(0.93,dt*60));}
else if(!reduce){step(1.6*dt,0);layers++;}
histT+=dt;if(histT>=1/30){histT=0;S.head=(S.head+1)%HN;copyHist(S.head);}
render(rot);
pollStats();if(fc%20===0)askStats();
if(!reduce&&T-lastSeq>45&&T-lastAct>10){if(!userBeta){beta=[8,12,16,20][Math.floor(Math.random()*4)];bs.value=String(beta);bv.textContent=beta.toFixed(1);}newSeq();}
if(!downs||downs<2){if(fc>40&&S.N>1024&&!QS.has('nodown')){perfT+=raw;perfN++;if(perfN===90){if(perfT/perfN>0.026){downs++;mkSim(S.N/2);L=Math.round(L*0.7);}perfT=0;perfN=0;}}}
if(fc%10===0){RL.textContent=layers.toLocaleString('en-US');RS.textContent=big(S.N*S.N*fps);if(Hm>=0){RH.textContent=Hm.toFixed(2)+' nats';RK.textContent=String(Math.max(1,Math.round(S.N*Math.exp(-Hm))));}else{RH.textContent='–';RK.textContent='–';}}};

const tick=now=>{if(dead)return;requestAnimationFrame(tick);const raw=last?Math.max(0,(now-last)/1000):1/60;last=now;if(!vis)return;try{frame(Math.min(0.05,raw),raw);}catch(e){fail(e);}};

cv.addEventListener('pointerdown',e=>{drag.on=true;drag.x=e.clientX;drag.y=e.clientY;drag.t=performance.now();drag.moved=0;yawV=0;pitchV=0;try{cv.setPointerCapture(e.pointerId);}catch(_){}});
cv.addEventListener('pointermove',e=>{const r=cv.getBoundingClientRect();ptr.x=e.clientX-r.left;ptr.y=e.clientY-r.top;ptr.in=true;lastAct=T;
if(drag.on){const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;drag.moved+=Math.abs(dx)+Math.abs(dy);yaw+=dx*0.006;pitch=Math.max(-1.1,Math.min(1.1,pitch+dy*0.006));yawV=dx*0.36;pitchV=dy*0.36;}});
const endDrag=()=>{if(drag.on&&drag.moved<6&&performance.now()-drag.t<400&&overSphere()){newSeq();lastAct=T;}drag.on=false;};
cv.addEventListener('pointerup',endDrag);cv.addEventListener('pointercancel',()=>{drag.on=false;});
cv.addEventListener('pointerleave',()=>{ptr.in=false;});
bs.addEventListener('input',()=>{beta=+bs.value;bv.textContent=beta.toFixed(1);userBeta=true;lastAct=T;});
newb.addEventListener('click',()=>{newSeq();lastAct=T;});
cv.addEventListener('webglcontextlost',e=>{e.preventDefault();fail();});
const vo=new IntersectionObserver(es=>{vis=es[0].isIntersecting;});vo.observe(hero);
let rsT=0;const ro=new ResizeObserver(()=>{clearTimeout(rsT);rsT=setTimeout(()=>{if(!dead)size(false);},120);});ro.observe(hero);
if(document.fonts&&document.fonts.ready)document.fonts.ready.then(()=>{if(!dead)size(false);});
window.__sphere={get layers(){return layers;},get n(){return S?S.N:0;},get fps(){return fps;},get H(){return Hm;},get dead(){return dead;}};

const coarse=matchMedia('(pointer: coarse)').matches||Math.min(innerWidth,innerHeight)<600;
if(matchMedia('(pointer: coarse)').matches)$('#c-h').textContent='Drag sideways to spin it, tap it for new tokens.';
size(true);mkSim(+QS.get('n')||(coarse?1024:4096));
if(reduce){for(let i=0;i<140;i++)step(0.08,0);layers=140;}
requestAnimationFrame(tick);
}
}
