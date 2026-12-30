'use strict';
{
const $ = selector => document.querySelector(selector);
const field = $('.field'), abliterate = $('#abliterate'), loader = $('.loader');
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
let canvas = $('canvas'), renderer, pending = false;
let now = 0, last = 0, frame = 0, amount = +abliterate.checked;
let quality = 1, slowFrames = 0, fastFrames = 0;
const columns = 416, rows = 144;
const heights = new Float32Array(columns*rows), removed = new Float32Array(columns*rows);
const trailCount = 8, pulseCount = 4;
// Five vec4s hold projection, camera, output, contact and velocity. The rest are x, z, age, strength.
const parameters = new Float32Array((5+trailCount+pulseCount)*4);
const trail = parameters.subarray(20,20+4*trailCount), waves = parameters.subarray(20+4*trailCount);
let head = 0, wave = 0, nextSample = 0, visible = true;
const pointer = {x:0,y:0,active:false,moved:0};
const clamp = (x,lo,hi) => Math.max(lo,Math.min(x,hi));

// Exact solution for a critically damped spring during one frame.
function spring() {
  return {
    x:0,v:0,
    follow(goal,rate,dt) {
      const delta = this.x-goal, decay = Math.exp(-rate*dt), step = (this.v+rate*delta)*dt;
      this.x = goal+(delta+step)*decay;
      this.v = (this.v-rate*step)*decay;
    }
  };
}
const yaw = spring(), pitch = spring(), worldX = spring(), worldZ = spring(), pressure = spring();

function updateView() {
  parameters[0] = now;
  parameters[1] = amount*amount*(3-2*amount);
  parameters[2] = .102+.033*Math.sin(now*.24);
  parameters[4] = Math.cos(yaw.x);
  parameters[5] = Math.sin(yaw.x);
  parameters[6] = .135+pitch.x;
  parameters[7] = yaw.x*.34;
  parameters[11] = pitch.x*.42;
}

function heightAt(x,z) {
  const col = (x/2.68+.5)*(columns-1), row = (z+1)*.5*(rows-1);
  const i = clamp(Math.floor(col),0,columns-2), j = Math.min(rows-2,Math.floor(row));
  const a = j*columns+i, b = a+columns, u = col-i, v = row-j;
  const sample = data => (1-v)*((1-u)*data[a]+u*data[a+1])+v*((1-u)*data[b]+u*data[b+1]);
  const drift = Math.sin(6*x+z*4+now*.53)+.55*Math.sin(x*15-z*5-now*.39);
  return sample(heights)-parameters[1]*sample(removed)+.022*drift;
}

// Invert perspective and the yawed, tilted camera. March the ray front to back
// through the same moving lattice the GPU draws, then bisect its first crossing.
// Over empty sky or below the mesh, keep the nearest silhouette within reach.
function contact() {
  const y = pointer.y/1.69, across = pointer.x-.26*y;
  const c = parameters[4], s = parameters[5], shear = parameters[2]+.18*across;
  const along = z => (across+parameters[7]-(s+c*shear)*z)/(c-s*shear);
  const distance = z => {
    const x = along(z), depth = c*z-s*x;
    const h = y*(1-.18*depth)+.098+depth*parameters[6]+parameters[11];
    return h-heightAt(x,z);
  };
  let best = Infinity, hit = 0, previous;
  for (let i=0; i<rows; i++) {
    const z = 1-2*i/(rows-1);
    if (Math.abs(along(z))>1.34) continue;
    const gap = distance(z);
    if (Math.abs(gap)<best) {
      hit = z;
      best = Math.abs(gap);
    }
    if (gap===0) break;
    if (gap*previous<0) {
      let back = z, front = z+2/(rows-1);
      for (let j=0; j<9; j++) {
        const mid = (front+back)/2;
        if (distance(mid)*gap>0) back = mid;
        else front = mid;
      }
      hit = (front+back)/2;
      break;
    }
    previous = gap;
  }
  return [along(hit),hit];
}
// Synthetic tensor section. Each row follows a different depth through the field.
// Store the row's inner product with the unit direction r alongside each sample.
function samples() {
  const {sin,cos,exp,pow,sqrt} = Math;
  const colX = new Float64Array(columns), r = new Float64Array(columns), row = new Float64Array(columns);
  const foldWeight = new Float64Array(columns);
  const stepX = 2.68/(columns-1), inv29 = 1/.29, inv245 = 1/.245, halfCol = columns >> 1;
  let seed = 542, norm = 0;
  for (let i=0; i<columns; i++) {
    const x = (i/(columns-1) - .5)*2.68;
    colX[i] = x;
    const ax = x < 0 ? -x : x;
    foldWeight[i] = .16 + .84*(ax*2.9 < 1 ? ax*2.9 : 1);
    const t1 = x/.022, t2 = x/.074;
    const ri = .69*exp(-t1*t1) + .31*exp(-t2*t2);
    r[i] = ri;
    norm += ri*ri;
  }
  const rootNorm = sqrt(norm), invNorm = 1/rootNorm;
  for (let i=0; i<columns; i++) r[i] *= invNorm;

  let cap = 113000*12, data = new Float32Array(cap), p = 0;
  const grow = need => {
    cap = Math.max(cap*2, p + need);
    const next = new Float32Array(cap);
    next.set(data.subarray(0, p));
    data = next;
  };

  for (let j=0; j<rows; j++) {
    const z = 2*j/(rows-1)-1;
    const za = (z-.13)/.87, zb = (z+.32)/.8, zr = z/.6;
    const az = .235*exp(-za*za), bz = .31*exp(-zb*zb);
    const ridgeScale = (.32*exp(-zr*zr) + .025*sin(13*z) + .044)*rootNorm;
    const z29 = 2.9*z, z3 = 3*z, z5 = 5*z, z7 = 7*z, z8 = 8*z, z4 = 4*z;
    let dot = 0;
    for (let i=0; i<columns; i++) {
      const x = colX[i], u = x + .12*sin(z29 + 2*x);
      const ua = (u+.74)*inv29, ub = (u-.67)*inv245;
      const a = az*exp(-ua*ua), b = bz*exp(-ub*ub);
      const fold = .065*sin(11*u - z3 + .9*sin(z5 + 4*x)) + .028*cos(18*x + z7);
      seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
      const fine = .009*sin(49*u + z8)*sin(12*x - z4) + .003*(seed/4294967296 - .5);
      const ri = r[i];
      const val = a + b + foldWeight[i]*fold + fine + ridgeScale*ri;
      row[i] = val;
      dot += val*ri;
    }
    const rowBase = j*columns, j9 = j%9===0, j24 = j%24===0, j2 = j%2===0, j3 = j%3===0;
    for (let i=0; i<columns; i++) {
      const x = colX[i], ri = r[i], ry = row[i], index = rowBase + i;
      seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
      const mag = seed/4294967296;
      seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
      const noise = seed/4294967296;
      heights[index] = ry;
      removed[index] = dot*ri;
      if (p + 1260 > cap) grow(1260);
      const m2 = mag*mag, m4 = m2*m2;
      // Regular lattice, brilliant contour rows, drifting outliers and soft light.
      const line = j9 || i%48===0;
      data[p]=x; data[p+1]=z; data[p+2]=ry; data[p+3]=dot; data[p+4]=ri; data[p+5]=0;
      data[p+6]=(line ? 1.25 : .32)+m4*1.6; data[p+7]=noise; data[p+8]=index; p+=12;
      if (j9) {
        const diff = (i+1<columns ? row[i+1] : ry) - ry;
        for (let k=1; k<4; k++) {
          const t = k*.25;
          data[p]=x+t*stepX; data[p+1]=z; data[p+2]=ry+t*diff; data[p+3]=dot; data[p+4]=ri;
          data[p+5]=0; data[p+6]=.5; data[p+7]=noise; data[p+8]=index; p+=12;
        }
      }
      seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
      if (seed/4294967296 < .21) {
        seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
        const r1 = seed/4294967296;
        seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
        const r2 = seed/4294967296;
        seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
        const r3 = seed/4294967296;
        seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
        const r4 = seed/4294967296;
        data[p]=x+.017*(r1-.5); data[p+1]=z+.04*(r2-.5); data[p+2]=ry+(r3-.43)*.49*pow(r4,1.4);
        data[p+3]=dot; data[p+4]=ri; data[p+5]=1; data[p+6]=.24+2.8*m4*m2*mag;
        data[p+7]=noise; data[p+8]=index; p+=12;
      }
      if (j24 && i%7===0) {
        for (let h=1; h<14; h++) {
          data[p]=x; data[p+1]=z; data[p+2]=ry-h*.009; data[p+3]=dot; data[p+4]=ri;
          data[p+5]=5; data[p+6]=.74-.045*h; data[p+7]=noise; data[p+8]=index; p+=12;
        }
      }
      seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
      if (seed/4294967296 < .034) {
        data[p]=x; data[p+1]=z; data[p+2]=ry; data[p+3]=dot; data[p+4]=ri;
        data[p+5]=2; data[p+6]=.12+.6*mag; data[p+7]=noise; data[p+8]=index; p+=12;
      }
      if (x > -.15 && x < .15) {
        data[p]=x; data[p+1]=z; data[p+2]=ry; data[p+3]=dot; data[p+4]=ri;
        data[p+5]=3; data[p+6]=.38+1.55*m2*mag; data[p+7]=noise; data[p+8]=index; p+=12;
        if (i===halfCol && j2) {
          for (let h=0; h<84; h++) {
            data[p]=x; data[p+1]=z; data[p+2]=h/84; data[p+3]=dot; data[p+4]=ri;
            data[p+5]=6; data[p+6]=mag; data[p+7]=noise; data[p+8]=index; p+=12;
          }
        }
        if (i%4===0 && j3) {
          data[p]=x; data[p+1]=z; data[p+2]=ry; data[p+3]=dot; data[p+4]=ri;
          data[p+5]=4; data[p+6]=.11+.48*mag; data[p+7]=noise; data[p+8]=index; p+=12;
        }
      }
    }
  }
  // Gradients of the stock surface and the removed component interpolate with the toggle.
  const total = columns*rows, dxScale = (columns-1)/2.68, dzScale = (rows-1)*columns/2;
  const gxH = new Float32Array(total), gzH = new Float32Array(total);
  const gxR = new Float32Array(total), gzR = new Float32Array(total);
  for (let n=0; n<total; n++) {
    const col = n%columns;
    const l = n - (col<7 ? col : 7), rgt = n + (columns-col-1<7 ? columns-col-1 : 7);
    const u = n>=3*columns ? n-3*columns : n, d = n+3*columns<total ? n+3*columns : n;
    const dx = dxScale/(rgt-l), dz = dzScale/(d-u);
    gxH[n] = (heights[rgt]-heights[l])*dx;
    gzH[n] = (heights[d]-heights[u])*dz;
    gxR[n] = (removed[rgt]-removed[l])*dx;
    gzR[n] = (removed[d]-removed[u])*dz;
  }
  for (let q=8; q<p; q+=12) {
    const n = data[q] | 0;
    data[q]   = gxH[n];
    data[q+1] = gzH[n];
    data[q+2] = gxR[n];
    data[q+3] = gzR[n];
  }
  return data.subarray(0, p);
}

// Both backends use this same math. Only the type names and local declarations differ.
const transform = `
  vec4 view = params[0];
  vec4 camera = params[1];
  vec4 screen = params[2];
  vec4 tip = params[3];
  vec2 speed = params[4].xy;
  float x = a.x;
  float z = a.y;
  float t = view.x;
  float k = view.y;
  float kind = b.y;
  float light = b.z;
  float seed = b.w;
  float component = a.w * b.x;
  float w = a.z - k * component;
  float hue = (1.0-k) * smoothstep(.001,.045,component);
  float drift = sin(6.0*x+z*4.0+t*.53) + .55*sin(x*15.0-z*5.0-t*.39);
  float lift = .022*drift;
  float size = 1.42 + .9*light;
  if(kind > 2.5 && kind < 4.5) {
    w = component*(1.0-.58*k) + k*(.232+.036*z);
    x = mix(x,x*.68+.098*z,k);
    hue = 1.0;
    light *= k*smoothstep(.001,.066,component)*(1.0-.48*abs(z));
    z *= 1.0-.93*k;
    x += k*component*.21;
    lift *= .36;
  }
  if(kind == 6.0) {
    float travel = a.z;
    w = mix(-.05-z*.051,.23+z*.036,travel);
    x = z*.098;
    z *= .07;
    hue = 1.0;
    size = 1.65;
    light = k*(.08+.55*light*light)*(.52+.48*cos(travel*8.0-t*2.2+seed*88.0));
    lift *= .36;
  }
  if(kind == 1.0) {
    lift += .026*sin(t*.63+seed*156.0);
    x += .018*cos(t*.26+seed*63.0);
    size *= 1.2;
    light *= (.34+.24*sin(seed*90.0+t))*(.35+.65*smoothstep(.3,.54,abs(x)));
  }
  // The wake pulls along the tangent and rebounds on the local surface normal.
  vec2 delta = a.xy-tip.xy;
  float r2 = dot(delta,delta);
  float focus = tip.z*exp(-r2*39.0);
  float wake = 0.0;
  float recoil = 0.0;
  float rowsLit = 0.0;
  float colsLit = 0.0;
  // Two narrow traveling traces stay locked to the nearest row and column.
  vec2 axes = abs(a.xy-tip.xy);
  float route = max(axes.x,axes.y);
  float beam = tip.z*(1.0-smoothstep(.0,.95,route))*(.64+.36*cos(13.0*route-9.0*t));
  rowsLit = beam*(1.0-smoothstep(.008,.026,axes.y));
  colsLit = beam*(1.0-smoothstep(.005,.016,axes.x));
  float front = 0.0;
  float ring = 0.0;
  float probe = 0.0;
  float ping = 0.0;
  for (int i = 0; i < ${trailCount}; i++) {
    vec4 p = params[5+i];
    if (p.w > 0.0) {
      vec2 d = abs(a.xy-p.xy);
      float age = p.z;
      float fade = p.w*(1.0-age*1.65);
      float wakeR = dot(d,d);
      float local = max(0.0,1.0-wakeR*14.0)*fade;
      wake = max(wake,local*local);
      recoil += local*local*sin(age*15.0-wakeR*95.0);
      float path = max(d.x,d.y);
      float crest = abs(path-age*2.8);
      float signal = fade*(1.0-smoothstep(.025,.31,crest));
      rowsLit = max(rowsLit,signal*(1.0-smoothstep(.006,.035,d.y)));
      colsLit = max(colsLit,signal*(1.0-smoothstep(.003,.017,d.x)));
    }
  }
  for (int i = 0; i < ${pulseCount}; i++) {
    vec4 p = params[${5+trailCount}+i];
    if (p.w > 0.0) {
      vec2 d = abs(a.xy-p.xy);
      float age = p.z;
      float radius = length(d);
      float phase = radius-1.42*age;
      float fade = 1.0-smoothstep(.18,1.34,age);
      float band = exp(-phase*phase*74.0)*fade;
      ring += band*cos(phase*23.0);
      front += fade*exp(-phase*phase*1100.0);
      float spark = fade*(1.0-smoothstep(.0,.48,abs(radius-2.42*age)));
      rowsLit += spark*(1.0-smoothstep(.006,.05,d.y));
      colsLit += spark*(1.0-smoothstep(.004,.025,d.x));
      probe += exp(-dot(d,d)*18.0-age*4.0);
      // A pulse travels back to the extracted direction, localized to the struck rows.
      float delay = age-.26*abs(p.x);
      ping += exp(-3.8*delay*delay-3.0*d.y*d.y)*smoothstep(-.06,.12,delay);
    }
  }
  ping = min(1.2,ping);
  probe = min(1.0,probe);
  float streak = min(1.5,rowsLit+colsLit);
  float liftWave = .105*focus+.03*wake+.021*recoil+.084*ring+.009*streak;
  float rest = lift;
  if (kind == 3.0 || kind == 4.0 || kind == 6.0) {
    lift += .09*ping+.035*sin(8.0*z-5.0*t)*ping+.022*focus;
    light *= 1.0+1.15*ping;
  } else {
    vec2 grad = slope.xy-k*slope.zw;
    vec3 normal = normalize(vec3(-grad.x,1.0,-grad.y));
    vec3 tangent = vec3(speed.x,dot(grad,speed),speed.y);
    vec3 flow = tangent/max(1.0,length(tangent));
    vec3 up = mix(normal,vec3(.0,1.0,.0),.62);
    vec3 offset = up*clamp(liftWave,-.07,.22)+flow*(.04*focus+.026*wake);
    x += offset.x;
    z += offset.z;
    lift += offset.y+.074*probe+.06*ping*hue;
    if (kind == 1.0 || kind == 5.0) {
      lift += probe*(.10+.125*seed);
    }
    hue = max(hue,min(1.0,probe+.48*ping*(1.0-k)*smoothstep(.001,.045,component)));
  }
  // Soften the impulse at the highest crests to preserve space below the lettering.
  lift = mix(lift,rest,.82*smoothstep(.15,.32,w-.135*z));
  // Projection happens only after the displacement and camera motion.
  float cameraX = camera.x*x+camera.y*z-camera.w;
  float cameraZ = camera.x*z-camera.y*x;
  float depth = 1.0/(1.0-.18*cameraZ);
  float y = (w+lift-.098-cameraZ*camera.z-screen.w)*depth;
  float sx = (cameraX+cameraZ*view.z)*depth+y*.26;
  float sy = y*1.69;
  float pulse = pow(.5+.5*cos(6.0*x+z*2.0-t*.88),12.0);
  float amount = (.74+.16*z+.48*pulse);
  vec3 c = mix(vec3(.06,.28,.54),vec3(.22,.988,1.0),smoothstep(.05,1.55,light));
  c = mix(c,vec3(.68,.94,1.0),smoothstep(1.65,2.7,light));
  c = mix(c,vec3(.27,.20,.74),smoothstep(.08,.45,z)*.8);
  c = mix(c,vec3(.49,.32,1.0),hue);
  light *= 1.0+hue*(1.0-k)*1.1;
  if(kind == 2.0 || kind == 4.0) {
    size = (32.0+seed*61.0);
    light *= .072;
  }
  float energy = min(1.5,.76*focus+.55*wake+front+streak);
  if (kind < 2.5 || kind == 5.0) {
    vec3 flash = mix(vec3(.17,.92,1.0),vec3(.49,.19,1.0),smoothstep(.0,.55,colsLit+probe+front));
    c = mix(c,flash,min(.92,energy));
    light *= 1.0+energy*1.25;
    if (kind != 2.0) {
      size += .42*energy+1.1*streak+.75*front;
      light += 1.45*streak+1.18*front;
    }
  }
  size *= view.w*depth;
  vec3 color = c*light*amount*screen.z;
`;
const glsl = `#version 300 es
precision highp float;
layout(location=0) in vec4 a;
layout(location=1) in vec4 b;
layout(location=2) in vec4 slope;
uniform vec4 params[${parameters.length/4}];
out vec3 radiance;
void main() {
  ${transform}
  gl_PointSize = size;
  gl_Position = vec4(sx,sy,0,1);
  radiance = color;
}`;
const sprite = `#version 300 es
precision highp float;
in vec3 radiance;
out vec4 outColor;
void main() {
  vec2 q = gl_PointCoord*2.-1.;
  float g = max(0.,1.-dot(q,q));
  outColor = vec4(radiance*g*g,1);
}`;

function webGL(data, existing) {
  const count = data.length/12;
  const gl = existing || canvas.getContext('webgl2',{alpha:false,depth:false,antialias:false});
  if (!gl) return;
  const p = gl.createProgram();
  function attach(type,source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader,source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(p,shader);
  }
  attach(gl.VERTEX_SHADER,glsl);
  attach(gl.FRAGMENT_SHADER,sprite);
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
  gl.useProgram(p);
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);
  for (let i=0;i<3;i++) {
    gl.vertexAttribPointer(i,4,gl.FLOAT,false,48,16*i);
    gl.enableVertexAttribArray(i);
  }
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE,gl.ONE);
  gl.clearColor(5/255,7/255,17/255,1);
  const uniforms = gl.getUniformLocation(p,'params[0]');
  canvas.addEventListener('webglcontextlost',lost,{once:true});
  return {
    name:'webgl2',
    draw() {
      gl.viewport(0,0,canvas.width,canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform4fv(uniforms,parameters);
      gl.drawArrays(gl.POINTS,0,count);
    }
  };
}

async function webGPU(data, adapterPromise) {
  const count = data.length/12;
  const adapter = await (adapterPromise || navigator.gpu?.requestAdapter());
  if (!adapter) return;
  const device = await adapter.requestDevice();
  const context = canvas.getContext('webgpu');
  if (!context) return;
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({device,format,alphaMode:'opaque'});
  const math = transform.replace(/(int|float|vec[234]) (\w+) =/g,'var $2 =')
    .replace(/vec([23])\(/g,'vec$1f(');
  const module = device.createShaderModule({code:`
struct Pair { a: vec4f, b: vec4f }
struct Weight { a: vec4f, b: vec4f, slope: vec4f }
@group(0) @binding(0) var<uniform> params: array<vec4f, ${parameters.length/4}>;
@group(0) @binding(1) var<storage,read> weights: array<Weight>;
@group(0) @binding(2) var<storage,read_write> points: array<Pair>;

@compute @workgroup_size(128)
fn update(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= arrayLength(&weights)) { return; }
  let a = weights[i].a;
  let b = weights[i].b;
  let slope = weights[i].slope;
  ${math}
  points[i] = Pair(vec4f(sx,sy,size/screen.x,size/screen.y),vec4f(color,1.0));
}

struct Vertex {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
  @location(1) radiance: vec3f
}
@vertex fn vertex(@builtin(vertex_index) id: u32,@location(0) pos: vec4f,@location(1) rgb: vec4f) -> Vertex {
  let corner = vec2f(f32(id & 1u),f32(id >> 1u))*2.0-1.0;
  return Vertex(vec4f(pos.xy + corner*pos.zw,0.0,1.0),corner,rgb.xyz);
}
@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let g = max(0.,1.-dot(v.uv,v.uv));
  return vec4f(v.radiance*g*g,1.0);
}`});
  const U = GPUBufferUsage;
  const weights = device.createBuffer({size:data.byteLength,usage:U.STORAGE|U.COPY_DST});
  const output = device.createBuffer({size:count*32,usage:U.STORAGE|U.VERTEX});
  const uniforms = device.createBuffer({size:parameters.byteLength,usage:U.UNIFORM|U.COPY_DST});
  device.queue.writeBuffer(weights,0,data);
  const blend = {srcFactor:'one',dstFactor:'one',operation:'add'};
  const [compute, render] = await Promise.all([
    device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'update'}}),
    device.createRenderPipelineAsync({layout:'auto',
      vertex:{module,entryPoint:'vertex',buffers:[{arrayStride:32,stepMode:'instance',attributes:[
        {shaderLocation:0,offset:0,format:'float32x4'},{shaderLocation:1,offset:16,format:'float32x4'}]}]},
      fragment:{module,entryPoint:'fragment',targets:[{format,blend:{color:blend,alpha:blend}}]},
      primitive:{topology:'triangle-strip'}
    })
  ]);
  const group = device.createBindGroup({layout:compute.getBindGroupLayout(0),
    entries:[uniforms,weights,output].map((buffer,binding)=>({binding,resource:{buffer}}))});
  device.lost.then(lost);
  return {
    name:'webgpu',
    draw() {
      device.queue.writeBuffer(uniforms,0,parameters);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(compute);
      pass.setBindGroup(0,group);
      pass.dispatchWorkgroups(Math.ceil(count/128));
      pass.end();
      const draw = encoder.beginRenderPass({colorAttachments:[{view:context.getCurrentTexture().createView(),
        clearValue:[5/255,7/255,17/255,1],loadOp:'clear',storeOp:'store'}]});
      draw.setPipeline(render);
      draw.setVertexBuffer(0,output);
      draw.draw(4,count);
      draw.end();
      device.queue.submit([encoder.finish()]);
    }
  };
}

function resize() {
  const width = field.clientWidth, height = field.clientHeight;
  if (!width || !height) return;
  const ratio = Math.max(1,Math.min(2,Math.max(1.25,devicePixelRatio),2400/width)*quality);
  canvas.width = Math.max(1,Math.round(width*ratio));
  canvas.height = Math.max(1,Math.round(height*ratio));
  parameters[3] = Math.max(.66,Math.min(1.55,width/1440)**.54)*ratio;
  parameters[10] = Math.min(1.4,Math.max(.53,height/560));
  parameters[8] = canvas.width;
  parameters[9] = canvas.height;
  if (renderer && visible) paint();
}
function paint() {
  updateView();
  renderer.draw();
}

function advance(dt) {
  const active = pointer.active;
  yaw.follow(active ? .063*pointer.x : 0,6,dt);
  pitch.follow(active ? .034*pointer.y : 0,6,dt);
  updateView();
  if (active) {
    const [x,z] = contact();
    if (pressure.x < .002) {
      worldX.x = x;
      worldZ.x = z;
      worldX.v = worldZ.v = 0;
    }
    worldX.follow(x,32,dt);
    worldZ.follow(z,28,dt);
  }
  const glide = clamp(1.4-(now-pointer.moved)*1.55,0,1);
  pressure.follow(active ? .32+.68*glide : 0,active ? 26 : 12,dt);
  const speed = Math.hypot(worldX.v,worldZ.v);
  const scale = pressure.x/(2+speed);
  parameters[12] = worldX.x;
  parameters[13] = worldZ.x;
  parameters[14] = pressure.x;
  parameters[16] = worldX.v*scale;
  parameters[17] = worldZ.v*scale;

  for (let i=0; i<trail.length; i+=4) {
    if ((trail[i+2]+=dt)>.6) trail[i+3]=0;
  }
  for (let i=0; i<waves.length; i+=4) {
    if ((waves[i+2]+=dt)>1.34) waves[i+3]=0;
  }
  if (active && glide>0 && now>=nextSample) {
    trail[head] = worldX.x;
    trail[head+1] = worldZ.x;
    trail[head+2] = 0;
    trail[head+3] = glide*pressure.x*(.48+.52*Math.min(1,speed*.65));
    head = (head+4)%trail.length;
    nextSample = now+.068;
  }
}
function tick(ms) {
  const rawDt = ms-last;
  const dt = clamp(rawDt*.001,0,.075);
  last = ms;
  if (rawDt > 65) {
    fastFrames = 0;
    if (++slowFrames >= 6 && quality > .65) {
      quality = Math.max(.65, +(quality - .15).toFixed(2));
      slowFrames = 0;
      resize();
    }
  } else if (rawDt > 0 && rawDt < 24 && quality < 1) {
    slowFrames = 0;
    if (++fastFrames >= 30) {
      quality = Math.min(1, +(quality + .15).toFixed(2));
      fastFrames = 0;
      resize();
    }
  } else {
    slowFrames = 0;
  }
  now += dt;
  // Keep the switch responsive at low frame rates without skipping the lift.
  const step = clamp(rawDt*.00132,0,.25);
  amount += clamp(+abliterate.checked-amount,-step,step);
  advance(dt);
  renderer.draw();
  frame = requestAnimationFrame(tick);
}
function sync() {
  cancelAnimationFrame(frame);
  if (renderer && !reduced.matches && visible && !document.hidden) {
    last = performance.now();
    frame = requestAnimationFrame(tick);
  } else if (renderer && reduced.matches) {
    amount = +abliterate.checked;
    paint();
  }
}
function lost() {
  document.documentElement.classList.remove('starting');
  field.classList.remove('live');
  cancelAnimationFrame(frame);
  renderer = null;
}
async function start() {
  if (pending || renderer || reduced.matches) return;
  pending = true;
  const adapterPromise = navigator.gpu?.requestAdapter?.();
  let gl = null;
  if (!adapterPromise) {
    try { gl = canvas.getContext('webgl2',{alpha:false,depth:false,antialias:false}); } catch {}
    if (!gl) { pending = false; return lost(); }
  }
  const data = samples();
  if (adapterPromise) {
    try { renderer = await webGPU(data, adapterPromise); } catch {}
  }
  if (!renderer) {
    if (!gl) {
      const next = document.createElement('canvas');
      canvas.replaceWith(next);
      canvas = next;
    }
    try { renderer = webGL(data, gl); } catch {}
  }
  pending = false;
  if (!renderer) return lost();
  amount = +abliterate.checked;
  resize();
  field.dataset.renderer = renderer.name;
  field.dataset.particles = data.length/12;
  field.classList.add('live');
  document.documentElement.classList.remove('starting');
  if (loader) setTimeout(() => { loader.hidden = true; }, 350);
  sync();
}
const stage = $('#top');
function release() {
  pointer.active = false;
}
function locate(event) {
  if (!event.isPrimary || reduced.matches || event.target.closest('.switch,header,.hero-actions')) return release();
  const rect = field.getBoundingClientRect();
  pointer.x = 2*(event.clientX-rect.left)/rect.width-1;
  pointer.y = clamp(1-2*(event.clientY-rect.top)/rect.height,-1,1);
  pointer.moved = now;
  pointer.active = true;
}
stage.addEventListener('pointermove',locate);
stage.addEventListener('pointerdown',event => {
  locate(event);
  if (!pointer.active || !renderer || event.button!==0) return;
  const [x,z] = contact();
  waves.set([x,z,0,1],wave);
  wave = (wave+4)%waves.length;
});
stage.addEventListener('pointerup',event => { if (event.pointerType!=='mouse') release(); });
stage.addEventListener('pointercancel',release);
stage.addEventListener('pointerleave',release);
window.addEventListener('blur',release);
window.addEventListener('scroll',release,{passive:true});
new IntersectionObserver(([entry]) => {
  visible = entry.isIntersecting;
  sync();
}).observe(field);
abliterate.addEventListener('change',() => { if (reduced.matches) sync(); });
document.addEventListener('visibilitychange',sync);
reduced.addEventListener('change',() => {
  if (!reduced.matches && !renderer) start();
  else sync();
});
new ResizeObserver(resize).observe(field);
if (!reduced.matches) requestAnimationFrame(() => setTimeout(start, 0));
}
