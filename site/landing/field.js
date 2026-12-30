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
async function samples(gpuPending) {
  let channel;
  const nextTurn = () => new Promise(resolve => {
    channel ||= new MessageChannel();
    channel.port1.onmessage = resolve;
    channel.port2.postMessage(0);
  });
  let sliceStart = performance.now();
  const {sin,cos,exp,log} = Math;
  const bell = x => exp(-x*x);
  const column = () => new Float64Array(columns);
  const r = column(), row = column(), weight = column();
  // Split the four mixed angles into column tables and per-row factors.
  const sin2 = column(), cos2 = column(), sin4 = column(), cos4 = column();
  const sin18 = column(), cos18 = column(), sin12 = column(), cos12 = column();
  const stepX = 2.68/(columns-1);
  const inv32 = 1/4294967296;
  let seed = 542, norm = 0;
  for (let i=0; i<columns; i++) {
    const x = i*stepX - 1.34;
    const s2 = sin(2*x), c2 = cos(2*x);
    sin2[i] = s2; cos2[i] = c2;
    sin4[i] = 2*s2*c2; cos4[i] = c2*c2 - s2*s2;
    sin18[i] = sin(18*x); cos18[i] = cos(18*x);
    sin12[i] = sin(12*x); cos12[i] = cos(12*x);
    weight[i] = .16 + .84*Math.min(1,Math.abs(x)*2.9);
    const ri = .69*bell(x/.022) + .31*bell(x/.074);
    r[i] = ri;
    norm += ri*ri;
  }
  const rootNorm = Math.sqrt(norm);
  for (let i=0; i<columns; i++) r[i] /= rootNorm;

  // The fixed grid and seed emit 112,243 particles.
  const data = new Float32Array(113000*12);
  const dxScale = (columns-1)/2.68, dxMid = dxScale/14;
  // Patch the stock and removed gradients as soon as the lower neighbor exists.
  const rowStart = new Int32Array(rows+1);
  function gradients(j) {
    const base = j*columns, u = j<3 ? base : base-3*columns, d = j+3<rows ? base+3*columns : base;
    const dz = (rows-1)*columns/2/(d-u);
    for (let q=rowStart[j]+8; q<rowStart[j+1]; q+=12) {
      const i = data[q] | 0;
      const l = i<7 ? base : base+i-7, rgt = i+7<columns ? base+i+7 : base+columns-1;
      const dx = rgt-l === 14 ? dxMid : dxScale/(rgt-l);
      data[q] = (heights[rgt]-heights[l])*dx;
      data[q+1] = (heights[d+i]-heights[u+i])*dz;
      data[q+2] = (removed[rgt]-removed[l])*dx;
      data[q+3] = (removed[d+i]-removed[u+i])*dz;
    }
  }

  function sampleRow(j,seed) {
    const z = 2*j/(rows-1)-1;
    const az = .235*bell((z-.13)/.87), bz = .31*bell((z+.32)/.8);
    const ridgeScale = (.32*bell(z/.6) + .025*sin(13*z) + .044)*rootNorm;
    const s29 = sin(2.9*z), c29 = cos(2.9*z), s5 = sin(5*z), c5 = cos(5*z);
    const s7 = sin(7*z), c7 = cos(7*z), s4 = sin(4*z), c4 = cos(4*z);
    let dot = 0;
    for (let i=0; i<columns; i++) {
      const x = i*stepX - 1.34, u = x + .12*(s29*cos2[i] + c29*sin2[i]);
      const ua2 = ((u+.74)*(1/.29))**2, ub2 = ((u-.67)*(1/.245))**2;
      const a = ua2 < 20 ? az*exp(-ua2) : 0, b = ub2 < 20 ? bz*exp(-ub2) : 0;
      const fold = .065*sin(11*u - 3*z + .9*(s5*cos4[i] + c5*sin4[i]))
        + .028*(cos18[i]*c7 - sin18[i]*s7);
      seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
      const fine = .009*sin(49*u + 8*z)*(sin12[i]*c4 - cos12[i]*s4) + .003*(seed*inv32 - .5);
      row[i] = a + b + weight[i]*fold + fine + ridgeScale*r[i];
      dot += row[i]*r[i];
    }
    return emitRow(j,z,dot,seed);
  }

  function emitRow(j,z,dot,seed) {
    let p = rowStart[j];
    // Each particle keeps its column in the first slope slot until gradients are ready.
    const j9 = j%9===0, j24 = j%24===0;
    for (let i=0; i<columns; i++) {
      const x = i*stepX - 1.34, ri = r[i], ry = row[i], n = j*columns+i;
      seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
      const mag = seed*inv32;
      seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
      const noise = seed*inv32;
      heights[n] = ry;
      removed[n] = dot*ri;
      const m2 = mag*mag, m4 = m2*m2;
      // Regular lattice, brilliant contour rows, drifting outliers and soft light.
      data[p]=x; data[p+1]=z; data[p+2]=ry; data[p+3]=dot; data[p+4]=ri; data[p+5]=0;
      data[p+6]=(j9 || i%48===0 ? 1.25 : .32)+m4*1.6; data[p+7]=noise; data[p+8]=i; p+=12;
      if (j9) {
        const diff = (i+1<columns ? row[i+1] : ry) - ry;
        for (let k=1; k<4; k++) {
          const t = k*.25;
          data[p]=x+t*stepX; data[p+1]=z; data[p+2]=ry+t*diff; data[p+3]=dot; data[p+4]=ri;
          data[p+5]=0; data[p+6]=.5; data[p+7]=noise; data[p+8]=i; p+=12;
        }
      }
      seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
      if (seed*inv32 < .21) {
        seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
        const r1 = seed*inv32;
        seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
        const r2 = seed*inv32;
        seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
        const r3 = seed*inv32;
        seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
        const r4 = seed*inv32;
        data[p]=x+.017*(r1-.5); data[p+1]=z+.04*(r2-.5); data[p+2]=ry+(r3-.43)*.49*exp(1.4*log(r4));
        data[p+3]=dot; data[p+4]=ri; data[p+5]=1; data[p+6]=.24+2.8*m4*m2*mag;
        data[p+7]=noise; data[p+8]=i; p+=12;
      }
      if (j24 && i%7===0) {
        for (let h=1; h<14; h++) {
          data[p]=x; data[p+1]=z; data[p+2]=ry-h*.009; data[p+3]=dot; data[p+4]=ri;
          data[p+5]=5; data[p+6]=.74-.045*h; data[p+7]=noise; data[p+8]=i; p+=12;
        }
      }
      seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
      if (seed*inv32 < .034) {
        data[p]=x; data[p+1]=z; data[p+2]=ry; data[p+3]=dot; data[p+4]=ri;
        data[p+5]=2; data[p+6]=.12+.6*mag; data[p+7]=noise; data[p+8]=i; p+=12;
      }
      if (x > -.15 && x < .15) {
        data[p]=x; data[p+1]=z; data[p+2]=ry; data[p+3]=dot; data[p+4]=ri;
        data[p+5]=3; data[p+6]=.38+1.55*m2*mag; data[p+7]=noise; data[p+8]=i; p+=12;
        if (i===columns/2 && j%2===0) {
          for (let h=0; h<84; h++) {
            data[p]=x; data[p+1]=z; data[p+2]=h/84; data[p+3]=dot; data[p+4]=ri;
            data[p+5]=6; data[p+6]=mag; data[p+7]=noise; data[p+8]=i; p+=12;
          }
        }
        if (i%4===0 && j%3===0) {
          data[p]=x; data[p+1]=z; data[p+2]=ry; data[p+3]=dot; data[p+4]=ri;
          data[p+5]=4; data[p+6]=.11+.48*mag; data[p+7]=noise; data[p+8]=i; p+=12;
        }
      }
    }
    rowStart[j+1] = p;
    return seed;
  }
  for (let j=0; j<rows; j++) {
    seed = sampleRow(j,seed);
    if (j >= 3) gradients(j-3);
    // Give GPU setup an early turn, then leave room for input and paint.
    if (j+1 < rows && ((gpuPending && j === 3) || performance.now()-sliceStart >= 28)) {
      await nextTurn();
      gpuPending = false;
      sliceStart = performance.now();
    }
  }
  for (let j=rows-3; j<rows; j++) gradients(j);
  channel?.port1.close();
  channel?.port2.close();
  return data.subarray(0,rowStart[rows]);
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
  // Both backends must overwrite the previous frame, even for invisible points.
  float sx = 9.0;
  float sy = 9.0;
  vec3 color = vec3(0.0);
  if (light <= 0.0) {
    size = 0.0;
  } else {
    float focus = 0.0;
    float wake = 0.0;
    float recoil = 0.0;
    float rowsLit = 0.0;
    float colsLit = 0.0;
    // Two narrow traveling traces stay locked to the nearest row and column.
    if (tip.z > 0.0) {
      vec2 axes = abs(a.xy-tip.xy);
      focus = tip.z*exp(-dot(axes,axes)*39.0);
      float route = max(axes.x,axes.y);
      float beam = tip.z*(1.0-smoothstep(.0,.95,route))*(.64+.36*cos(13.0*route-9.0*t));
      rowsLit = beam*(1.0-smoothstep(.008,.026,axes.y));
      colsLit = beam*(1.0-smoothstep(.005,.016,axes.x));
    }
    float front = 0.0;
    float ring = 0.0;
    float probe = 0.0;
    float ping = 0.0;
    for (int j = 0; j < ${trailCount}; j++) {
      vec4 p = params[5+j];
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
    for (int j = 0; j < ${pulseCount}; j++) {
      vec4 p = params[${5+trailCount}+j];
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
    } else if (liftWave != 0.0 || focus+wake+probe+ping > 0.0) {
      // The wake pulls along the tangent and rebounds on the local surface normal.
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
    sx = (cameraX+cameraZ*view.z)*depth+y*.26;
    sy = y*1.69;
    // Repeated multiplication changes a few rounded color channels on both backends.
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
    color = c*light*amount*screen.z;
  }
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

function webGL() {
  const gl = canvas.getContext('webgl2',{alpha:false,depth:false,antialias:false});
  if (!gl) return;
  const p = gl.createProgram();
  function attach(type,source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader,source);
    gl.compileShader(shader);
    gl.attachShader(p,shader);
  }
  attach(gl.VERTEX_SHADER,glsl);
  attach(gl.FRAGMENT_SHADER,sprite);
  gl.linkProgram(p);
  gl.flush();
  return data => {
    if (!gl.getProgramParameter(p,gl.LINK_STATUS)) return;
    const count = data.length/12;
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
  };
}

async function webGPU(adapter) {
  if (!adapter) return;
  const device = await adapter.requestDevice();
  const context = canvas.getContext('webgpu');
  if (!context) return;
  let isLost = false;
  device.lost.then(() => {
    isLost = true;
    if (renderer?.device === device) lost();
  });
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
  const blend = {srcFactor:'one',dstFactor:'one',operation:'add'};
  const [compute,render] = await Promise.all([
    device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'update'}}),
    device.createRenderPipelineAsync({layout:'auto',
      vertex:{module,entryPoint:'vertex',buffers:[{arrayStride:32,stepMode:'instance',attributes:[
        {shaderLocation:0,offset:0,format:'float32x4'},{shaderLocation:1,offset:16,format:'float32x4'}]}]},
      fragment:{module,entryPoint:'fragment',targets:[{format,blend:{color:blend,alpha:blend}}]},
      primitive:{topology:'triangle-strip'}
    })
  ]);
  return data => {
    if (isLost) return;
    const count = data.length/12;
    const U = GPUBufferUsage;
    const weights = device.createBuffer({size:data.byteLength,usage:U.STORAGE|U.COPY_DST});
    const output = device.createBuffer({size:count*32,usage:U.STORAGE|U.VERTEX});
    const uniforms = device.createBuffer({size:parameters.byteLength,usage:U.UNIFORM|U.COPY_DST});
    device.queue.writeBuffer(weights,0,data);
    const group = device.createBindGroup({layout:compute.getBindGroupLayout(0),
      entries:[uniforms,weights,output].map((buffer,binding)=>({binding,resource:{buffer}}))});
    return {
      name:'webgpu',device,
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
  };
}

function resize(draw = true) {
  const width = field.clientWidth, height = field.clientHeight;
  if (!width || !height) return;
  const ratio = Math.max(1,Math.min(2,Math.max(1.25,devicePixelRatio),2400/width)*quality);
  const cw = Math.round(width*ratio), ch = Math.round(height*ratio);
  if (canvas.width !== cw) canvas.width = cw;
  if (canvas.height !== ch) canvas.height = ch;
  parameters[3] = Math.max(.66,Math.min(1.55,width/1440)**.54)*ratio;
  parameters[10] = clamp(height/560,.53,1.4);
  parameters[8] = cw;
  parameters[9] = ch;
  if (draw && renderer && visible) paint();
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
      resize(false);
    }
  } else if (rawDt > 0 && rawDt < 24 && quality < 1) {
    slowFrames = 0;
    if (++fastFrames >= 30) {
      quality = Math.min(1, +(quality + .15).toFixed(2));
      fastFrames = 0;
      resize(false);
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
  let gpu, gl;
  try { gpu = navigator.gpu?.requestAdapter?.().then(webGPU).catch(() => null); } catch {}
  if (!gpu) {
    try { gl = webGL(); } catch {}
    if (!gl) { pending = false; return lost(); }
  }
  const data = await samples(!!gpu);
  try { renderer = (gl || await gpu)?.(data); } catch {}
  if (gpu && !renderer) {
    const next = document.createElement('canvas');
    canvas.replaceWith(next);
    canvas = next;
    try { renderer = webGL()?.(data); } catch {}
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
new ResizeObserver(() => resize()).observe(field);
if (!reduced.matches) requestAnimationFrame(() => setTimeout(start, 0));
}
