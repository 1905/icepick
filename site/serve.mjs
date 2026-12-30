// Shows a built site on this computer with the headers it was built for: node site/serve.mjs [staging|production|<folder>] [--port 8080] [--gzip]
import {createServer} from 'node:http';
import {readFileSync,readdirSync,existsSync} from 'node:fs';
import {join,extname} from 'node:path';
import {pathToFileURL} from 'node:url';
const KINDS={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8',
  '.png':'image/png','.txt':'text/plain; charset=utf-8','.xml':'application/xml; charset=utf-8',
  '.woff2':'font/woff2','.webp':'image/webp','.avif':'image/avif','.svg':'image/svg+xml'};

export const serve=async(folder,{port=0,brotli=true}={})=>{
 // all files are read once, so only what is in the folder can ever be sent
 const files=new Map(),rules=JSON.parse(readFileSync(join(folder,'headers.json')));
 for(const name of readdirSync(join(folder,'www'),{recursive:true}))if(KINDS[extname(name)]){const p=join(folder,'www',name);files.set(name,{plain:readFileSync(p),br:existsSync(p+'.br')&&readFileSync(p+'.br'),gzip:existsSync(p+'.gz')&&readFileSync(p+'.gz')})}
 const server=createServer((req,res)=>{const path=req.url.split('?')[0];
  if(/^\/buy(\/|$)/.test(path))return res.writeHead(302,{Location:'/'}).end(); // as in nginx.conf
  const name=path.slice(1)+(path.endsWith('/')?'index.html':''),f=files.get(name);if(!f)return res.writeHead(404).end('Not found\n');
  const ok=req.headers['accept-encoding']||'',code=brotli&&f.br&&/\bbr\b/.test(ok)?'br':f.gzip&&/\bgzip\b/.test(ok)?'gzip':'plain';
  res.writeHead(200,{'Content-Type':KINDS[extname(name)],...rules[name]||rules.hashed,'Content-Length':f[code].length,...f.gzip&&{Vary:'Accept-Encoding'},...code!=='plain'&&{'Content-Encoding':code}}).end(f[code])});
 await new Promise(ok=>server.listen(port,'127.0.0.1',ok));
 return{url:`http://127.0.0.1:${server.address().port}`,close:()=>{server.closeAllConnections();server.close()}};
};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const a=process.argv.slice(2),which=a[0]&&!a[0].startsWith('--')?a[0]:'staging',port=a.includes('--port')?+a[a.indexOf('--port')+1]:8080;
 const s=await serve(existsSync(join(which,'headers.json'))?which:join(import.meta.dirname,'dist',which),{port,brotli:!a.includes('--gzip')});console.log(s.url)}
