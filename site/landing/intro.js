// Activate the deferred stylesheet and keep the particle loader up until the renderer takes over.
{
  const d=document,h=d.documentElement,c=d.getElementById('below-css');
  const on=()=>{
    if(c.media==='all')return;
    c.media='all';
    if(location.hash&&!scrollY)d.getElementById(location.hash.slice(1))?.scrollIntoView();
  };
  if(c.sheet)on();
  else c.addEventListener('load',on,{once:true});
  if(!matchMedia('(prefers-reduced-motion: reduce)').matches){
    h.classList.add('starting');
    const off=()=>h.classList.remove('starting');
    d.getElementById('field-js').addEventListener('error',off,{once:true});
    setTimeout(off,8000);
  }
}
