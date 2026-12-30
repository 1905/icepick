// Pictures of the whole page, by hand and not in the CI, because it needs a browser: node site/tests/pictures.mjs <folder of playwright> <folder for the pictures> [widths] [staging|production]
// It fails if the page is wider than the window or the browser reports an error.
import {createRequire} from 'node:module';
import {join} from 'node:path';
import {mkdirSync} from 'node:fs';
import {serve} from '../serve.mjs';
const [from,to,widths='390,820,1440',site='staging']=process.argv.slice(2),{chromium}=createRequire(join(from,'x.js'))('playwright');mkdirSync(to,{recursive:true});
const s=await serve(join(import.meta.dirname,'../dist',site)),b=await chromium.launch();let bad=0;
for(const width of widths.split(',').map(Number)){const c=await b.newContext({viewport:{width,height:width<500?844:width<900?1180:900},reducedMotion:'reduce'}),p=await c.newPage(),errors=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>m.type()==='error'&&errors.push(m.text()));
 await p.goto(s.url+'/');await p.evaluate(async()=>{for(const i of document.images)i.loading='eager';for(let y=0;y<document.body.scrollHeight;y+=innerHeight*.9){scrollTo(0,y);await new Promise(r=>setTimeout(r,50))}scrollTo(0,0);await Promise.all([document.fonts.ready,...[...document.images].map(i=>i.decode())])});
 await p.screenshot({path:join(to,`${site}-${width}.png`),fullPage:true});if(await p.evaluate(()=>document.documentElement.scrollWidth>innerWidth))errors.push('wider than the window');
 if(errors.length){bad++;console.log(width,errors.join(' | '))}await c.close()}
await b.close();s.close();console.log(bad?`${bad} pictures are not right`:`${widths}: no error, nothing wider than the window`);process.exit(bad?1:0);
