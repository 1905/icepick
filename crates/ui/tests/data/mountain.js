// Runs the mountain code of the design with a false canvas and writes what it draws, for the tests in src/mountain/scene.rs:
//   node mountain.js <icepick-app-2.html> <folder for the two text files>
// A line of colors: name, time in ms, another frame follows, level, beam, search light, sky (3 colors), 144 facets.
const fs=require('fs')
const html=fs.readFileSync(process.argv[2],'utf8')
const src=html.slice(html.indexOf("const rgb=h=>"),html.indexOf('function light(){'))
const make=new Function('E',`with(E){${src}
return {facets,stars,paint,scene,moods,get shown(){return shown},get level(){return level},phase(p,t,from){came=from;phaseAt=t;},reset(){shown=null;paintAt=0;level=0}}}`)
function env(){return {S:{phase:'off',kind:'',menu:false},busy:false,still:false,calm:false,devicePixelRatio:1,_soon:false,_paying:false,_progress:0,_step:4,
 soon(){return this_._soon},paying(){return this_._paying},progress(){return this_._progress},step(){return this_._step},going(){return this_.S.phase==='checking'||this_.S.phase==='stopping'||this_.S.phase==='starting'&&this_.S.kind!=='late'},
 $(){return canvas},Math,Array,Number}}
let fills=[],colors=[]
const grad=()=>({stops:[],addColorStop(o,c){this.stops.push([o,c])}})
const g={setTransform(){},createLinearGradient(...a){const q=grad();q.at=a;return q},fillRect(){},beginPath(){},lineTo(){},closePath(){},fill(){if(typeof this.fillStyle==='string')colors.push(this.fillStyle);else fills.push(this.fillStyle)},stroke(){}}
const canvas={clientWidth:258,clientHeight:318,width:0,height:0,getContext:()=>g}
let this_
const hex=c=>c.match(/\d+/g).slice(0,3).map(v=>(+v).toString(16).padStart(2,'0')).join('')
function run(name,set,frames){
  this_=env();Object.assign(this_,set.e||{});Object.assign(this_.S,set.s||{});const m=make(this_)
  const out=[]
  for(const f of frames){if(f.e)Object.assign(this_,f.e);if(f.s)Object.assign(this_.S,f.s);if(f.phase)m.phase(f.phase.s,f.phase.at,f.phase.from);colors=[];fills=[];const moving=m.paint(f.t);out.push(`${name} ${f.t} ${moving?1:0} ${m.level.toFixed(6)} ${m.shown.beam.toFixed(6)} ${m.shown.search.toFixed(6)} ${m.shown.sky.map(v=>v.map(x=>Math.round(x).toString(16).padStart(2,'0')).join('')).join(' ')} ${colors.map(hex).join('')}`)}
  return out
}
const lines=[]
const still={e:{still:true}}
const e=(o,s)=>({e:{still:true,...o},s})
const one=[{t:1000}]
lines.push(...run('still-dark',e({}, {phase:'off'}),one))
lines.push(...run('still-search',e({}, {phase:'checking'}),one))
lines.push(...run('still-climb-30',e({_paying:true,_progress:.3},{phase:'starting'}),one))
lines.push(...run('still-climb-80',e({_paying:true,_progress:.8},{phase:'starting'}),one))
lines.push(...run('still-on',e({_paying:true,busy:true},{phase:'ready'}),one))
lines.push(...run('still-quiet',e({_paying:true},{phase:'ready'}),one))
lines.push(...run('still-soon',e({_paying:true,_soon:true},{phase:'ready'}),one))
lines.push(...run('still-drain',e({_paying:true},{phase:'stopping'}),one))
lines.push(...run('still-red',e({_paying:true},{phase:'failed'}),one))
lines.push(...run('still-half',e({_paying:true},{phase:'failed',kind:'stop'}),one))
// Moving: a whole session, one frame every 33 ms, some frames are kept.
const all=[],keep=[]
let t=1000;const add=(ms,o={})=>{const n=Math.round(ms/33);for(let i=0;i<n;i++){t+=33;all.push({t,...(i===0?o:{})})}}
all.push({t:1000})
const at=()=>t+33
add(1500,{s:{phase:'checking'},phase:{at:at(),from:'off'}});keep.push(t)
add(1500,{s:{phase:'off'},phase:{at:at(),from:'checking'}});keep.push(t)
add(1200,{s:{phase:'starting'},e:{_step:0,_progress:0},phase:{at:at(),from:'off'}});keep.push(t)
add(2000,{e:{_step:4,_progress:.5,_paying:true}});keep.push(t)
add(600,{s:{phase:'ready'},phase:{at:at(),from:'starting'}});keep.push(t)
add(2600);keep.push(t)
add(1500,{e:{busy:true}});keep.push(t)
add(700,{s:{phase:'stopping'},e:{busy:false},phase:{at:at(),from:'ready'}});keep.push(t)
add(3000);keep.push(t)
add(400,{s:{phase:'off'},e:{_paying:false},phase:{at:at(),from:'stopping'}});keep.push(t)
add(3000);keep.push(t)
lines.push(...run('session',{s:{phase:'off'}},all).filter(l=>keep.includes(+l.split(' ')[1])))
fs.writeFileSync(process.argv[3]+'/mountain-colors.txt',lines.join('\n')+'\n')
this_=env();const m=make(this_)
fs.writeFileSync(process.argv[3]+'/mountain-facets.txt',m.facets.map(f=>[...f.p.flatMap(p=>[p[0],p[1]]),f.h,f.s,f.far?1:0,f.r].map(v=>+v.toFixed(6)).join(' ')).join('\n')+'\n')
