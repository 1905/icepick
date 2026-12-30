// node site/tests/browser.mjs <folder containing Playwright> [--gpu | --native-gpu] [--shots <directory>]
import {createRequire} from 'node:module';
import {join, resolve} from 'node:path';
import assert from 'node:assert/strict';
import {serve} from '../serve.mjs';

const {chromium} = createRequire(resolve(process.argv[2], 'x.js'))('playwright');
const releases = 'https://github.com/1905/icepick/releases/';
const native = process.argv.includes('--native-gpu');
const gpu = native || process.argv.includes('--gpu');
const shots = process.argv.includes('--shots') && process.argv[process.argv.indexOf('--shots') + 1];
const browser = await chromium.launch({
  executablePath:process.env.CHROMIUM,
  args:gpu ? ['--enable-unsafe-webgpu','--enable-features=Vulkan','--disable-vulkan-surface','--disable-gpu-rasterization',
    ...native ? ['--use-angle=vulkan','--use-vulkan=native'] :
      ['--enable-unsafe-swiftshader','--use-angle=swiftshader','--use-vulkan=swiftshader']] : []
});
const production = await serve(join(import.meta.dirname, '../dist/production'));
const staging = await serve(join(import.meta.dirname, '../dist/staging'));

async function test(site, viewport, mode, check, spoof) {
  const [width, height] = viewport;
  const page = await browser.newPage({
    viewport:{width,height}, javaScriptEnabled:mode !== 'off', reducedMotion:mode === 'reduce' ? 'reduce' : 'no-preference',
    permissions:['clipboard-read','clipboard-write']
  });
  page.setDefaultTimeout(mode === 'webgpu' || mode === 'webgl2' ? 30000 : 10000);
  const errors = [];
  page.on('console', m => {
    if (m.type() === 'error' || /shader|content security policy/i.test(m.text())) errors.push(m.text());
  });
  page.on('pageerror', error => errors.push(error.message));
  page.on('requestfailed', req => errors.push([req.url(),req.failure()]));
  page.on('request', req => {
    if (!req.url().startsWith(site.url + '/') && !req.url().startsWith('data:')) errors.push(req.url());
  });
  page.on('response', res => { if (res.status() >= 400) errors.push(res.url()); });
  await page.addInitScript(({mode,spoof}) => {
    if (spoof) {
      const {platform,arch,nav,touch=0} = spoof;
      Object.defineProperty(navigator,'userAgentData',{value:platform && {
        platform,getHighEntropyValues:async () => ({architecture:arch})
      }});
      if (nav) Object.defineProperty(navigator,'platform',{value:nav});
      Object.defineProperty(navigator,'maxTouchPoints',{value:touch});
    }
    if (mode === 'webgl2' || mode === 'none') Object.defineProperty(navigator,'gpu',{value:undefined});
    if (mode === 'none') HTMLCanvasElement.prototype.getContext = () => null;
    // Record the projection actually sent to the GPU, including intermediate frames.
    if (mode === 'webgpu' || mode === 'webgl2') {
      const webgpu = mode === 'webgpu';
      const api = webgpu ? GPUQueue.prototype : WebGL2RenderingContext.prototype;
      const method = webgpu ? 'writeBuffer' : 'uniform4fv';
      const send = api[method];
      window.projections = [];
      api[method] = function(...args) {
        const data = args[webgpu ? 2 : 1];
        if (!webgpu || args[0].usage & GPUBufferUsage.UNIFORM) window.projections.push(data[1]);
        return send.apply(this,args);
      };
    }
  }, {mode,spoof});
  try {
    await page.goto(site.url);
    await page.evaluate(() => document.fonts.ready);
    const shot = async (name, section) => {
      if (!shots) return;
      const path = join(shots,String(width),mode+'-'+name+'.png');
      if (section) await page.locator(section).screenshot({path});
      else await page.screenshot({path});
    };
    assert.equal(await page.getByRole('switch',{name:'Abliterate',exact:true}).isChecked(),false);
    assert.equal(await page.locator('button:not(.copy), #motion, #stop-demo, #again, [data-hours]').count(),0);
    assert.doesNotMatch(await page.textContent('body'),/W′ =|Simulate stop|Restart demo/);
    if (mode === 'reduce' && width === 1440) {
      const layout = await page.evaluate(() => ({
        height:document.documentElement.scrollHeight, words:document.body.innerText.trim().split(/\s+/).length,
        app:document.querySelector('#app').offsetTop, download:document.querySelector('#download').offsetTop
      }));
      assert.ok(layout.height >= 5500 && layout.height <= 7500, JSON.stringify(layout));
      assert.ok(layout.words >= 650 && layout.words <= 800, JSON.stringify(layout));
      assert.ok(layout.app <= height && layout.download < height * 2, JSON.stringify(layout));
    }
    await check(page, shot, mode);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    assert.deepEqual(errors, []);
    console.log(width, mode, check.name, spoof?.platform || spoof?.nav || '');
  } finally {
    await page.close();
  }
}

async function still(page, shot, mode) {
  const background = () => page.evaluate(() => getComputedStyle(document.querySelector('.field'),'::before').backgroundImage);
  const stock = async () => {
    assert.ok(!await page.isChecked('#abliterate'));
    assert.match(await background(), /stock\.[a-f0-9]+\.(avif|webp)/);
    assert.doesNotMatch(await background(), /abliterated\./);
  };
  await stock();
  assert.equal(await page.locator('.field.live').count(), 0);
  assert.equal(await page.evaluate(() => document.getAnimations().length), 0);
  await shot('stock');
  await page.click('[for=abliterate]');
  assert.ok(await page.isChecked('#abliterate'));
  // With scripts disabled, Chromium already fetched this still for the footer.
  await page.waitForFunction(() => performance.getEntriesByType('resource').some(r =>
    /abliterated\.[a-f0-9]+\.avif/.test(r.name)));
  await page.waitForTimeout(200);
  assert.match(await background(), /abliterated\.[a-f0-9]+\.(avif|webp)/);
  await shot('abliterated');
  await page.press('#abliterate','Space');
  await stock();
  await shot('restored');
  await page.click('[for=qwen]');
  assert.match(await page.innerText('#results'), /546 tok\/s/);
  await page.click('[for=muse]');
  assert.match(await page.innerText('#results'), /510 tok\/s/);
  assert.deepEqual(await page.locator('.metrics dt').allInnerTexts(),
    ['25K prompt read','Refusals','First token on follow-up']);
  const metrics = await page.locator('.metrics > div').evaluateAll(nodes =>
    nodes.map(el => ({top:el.offsetTop, width:el.offsetWidth, full:el.parentElement.clientWidth})));
  if (page.viewportSize().width > 780) assert.ok(metrics.every(row => row.top === metrics[0].top));
  else assert.ok(metrics.every(row => row.width === row.full));
  await shot('benchmarks','#benchmarks');
  await page.click('#speed summary');
  assert.equal(await page.locator('#work tbody tr:visible').count(),7);
  assert.match(await page.innerText('#work .fine'),/Speedups use unrounded rates/);
  assert.equal(await page.isVisible('#race'),mode !== 'off');
  assert.equal(await page.innerText('#speed summary'),
    mode === 'off' ? 'All 7 workloads' : 'All 7 workloads and Python simulation');
  if (mode !== 'off') assert.equal(await page.innerText('#race h3'),'900-token Python simulation at measured speeds');
  await page.click('[for=qwen]');
  assert.match(await page.innerText('#work'),/2,073/);
  await page.click('#speed summary');
  await page.click('#hardware summary');
  assert.equal(await page.locator('.matrix tbody [scope=row]:visible').count(),5);
  const flagship = page.locator('.matrix tr').filter({hasText:'RTX 5090'});
  assert.match(await flagship.locator('td:last-child').innerText(),/^600 tok\/s\s+\$0\.19\/1M$/);
  assert.deepEqual(await page.locator('.matrix .arch span:visible').allInnerTexts(),
    ['Image A · 115.9 MiB','Image B · 147.6 MiB']);
  await page.click('#hardware summary');
  assert.equal(await page.isVisible('.explorer'),mode !== 'off');
  await shot('hardware','#hardware');
  if (mode === 'off') await workflow(page,shot);
  await setup(page, shot);
  await privacy(page, shot, mode === 'none');
  await providers(page, shot, mode);
}

async function providers(page, shot, mode) {
  const table = page.getByRole('table',{name:'GPU cloud compatibility'});
  assert.deepEqual(await table.getByRole('rowheader').allInnerTexts(), ['Lium','Vast','RunPod']);
  const referral = table.getByRole('link',{name:'Lium',exact:true});
  assert.ok(await referral.isVisible());
  assert.equal(await referral.getAttribute('href'),'https://lium.io/register?ref=LIUM-0ACHKZFB');
  assert.deepEqual(await table.locator('thead th').allTextContents(),['Cloud account','Payment methods','Notes']);
  assert.equal(await table.locator('td:visible').count(),6);
  assert.doesNotMatch(await table.innerText(),/\$/);
  const warning = table.getByText('KYC for crypto',{exact:true});
  assert.ok(await warning.isVisible());
  assert.equal(await warning.evaluate(el => getComputedStyle(el).color),'rgb(255, 184, 77)');
  assert.equal(await table.locator('tbody tr:last-child td:last-child').innerText(),'KYC for crypto');
  assert.equal(await page.locator('#providers a[href="#price"]').count(),0);
  assert.equal(await page.innerText('#providers > #price > h3'),'GPU bill');
  assert.equal(await page.innerText('#price #calc .bill h3'),'Per million output tokens, writing code');
  assert.match(await page.innerText('#price > .fine'),/nonstop code output; prose costs more\./);
  if (mode !== 'off') assert.equal(await page.innerText('#calc legend'),'GPU and starting rate');
  await shot('providers','#providers');
  assert.equal(await page.isVisible('#calc .controls'),mode !== 'off');
  assert.equal(await page.innerText('.total b'),'$48.00');
  if (mode === 'off') assert.match(await page.innerText('#calc'),/Enable JavaScript to adjust/);
  await page.click('#hardware a[href="#price"]');
  assert.ok(page.url().endsWith('#price'));
  assert.equal(await page.locator('#price:target').count(),1);
  if (mode !== 'off') {
    await page.waitForFunction(() => Math.abs(document.querySelector('#price').getBoundingClientRect().top) < 1);
  }
  assert.equal(await page.innerText('.total b'),mode === 'off' ? '$48.00' : '$21.60');
  await shot('price','#price');
  for (const section of ['#benchmarks','#hardware','#providers','#price']) {
    assert.ok(await page.locator(section).evaluate(el => el.scrollWidth <= el.clientWidth),section);
  }
}

async function setup(page, shot) {
  const tools = page.locator('#agents .tools');
  assert.deepEqual(await tools.locator('h3:visible').allInnerTexts(),
    ['OpenCode','Local OpenAI-compatible API','Native image input']);
  assert.match(await tools.innerText(),/Start GPU.*Open in OpenCode.*icepick opencode setup/s);
  assert.match(await tools.innerText(),/Ctrl\+T.*#low #medium #high #xhigh.*#off #low #high #xhigh/s);
  assert.equal(await page.innerText('.local-api code'),'http://127.0.0.1:8933/v1');
  assert.match(await tools.innerText(),/Use this URL and your Icepick API key\. Claude Code needs an adapter\./);
  assert.ok(await page.isVisible('#vision-title'));
  assert.deepEqual(await page.locator('#vision b').allTextContents(),['13/14','13/14']);
  assert.equal(await page.innerText('#vision .fine'),
    '14 test screenshots: code errors, layouts, tables and charts, including 4K.');
  for (const section of ['#agents','#vision']) {
    assert.ok(await page.locator(section).evaluate(el => el.scrollWidth <= el.clientWidth),section);
    await shot(section.slice(1),section);
  }
}

async function privacy(page, shot, moving) {
  await page.mouse.move(1,1);
  await page.locator('#route').scrollIntoViewIfNeeded();
  await page.locator('#route img').evaluate(image => image.decode());
  assert.equal(await page.locator('#privacy input, #privacy button').count(),0);
  assert.deepEqual(await page.locator('#privacy dt:visible').allInnerTexts(),['Your machine','SSH tunnel','Rented GPU']);
  assert.equal(await page.locator('#privacy dd:visible').count(),3);
  assert.match(await page.innerText('.connection'),/The private key stays on your computer\. No telemetry\./);
  assert.match(await page.innerText('.connection'),/Follow-ups send only what changed\./);
  assert.equal(await page.innerText('.weights-list p'),
    'Icepick pins each Hugging Face commit and checks every file before loading.');
  assert.match(await page.innerText('.connection div:last-child dd'),/host could still read RAM/);
  const packets = page.locator('#route svg');
  const motionCount = () => packets.evaluate(el => el.getAnimations({subtree:true}).length);
  if (moving) {
    await page.waitForSelector('#route.running');
    assert.equal(await motionCount(),4);
    const offset = () => page.locator('.delta').evaluate(el => getComputedStyle(el).strokeDashoffset);
    const start = await offset();
    await page.waitForTimeout(100);
    assert.notEqual(await offset(),start);
  } else {
    assert.equal(await motionCount(),0);
  }
  await shot('privacy','#privacy');
  assert.ok(await page.locator('#privacy').evaluate(el => el.scrollWidth <= el.clientWidth));
}

async function copyCommand(page, name, expected) {
  const button = page.getByRole('button',{name,exact:true});
  if (name === 'Copy macOS install command') await button.press('Enter');
  else await button.click();
  await button.locator('..').getByText('Copied',{exact:true}).waitFor();
  assert.equal(await page.evaluate(() => navigator.clipboard.readText()),expected);
}

async function packages(page, shot, dev, js) {
  const path = dev ? 'dev' : 'app';
  const root = releases+(dev ? 'download/dev/' : 'download/v0.5.0/');
  const installers = releases+(dev ? 'download/dev/' : 'latest/download/');
  const app = dev ? 'icepick-dev' : 'icepick';
  const brew = '1905/tap/'+app;
  const zip = dev ? 'icepick-dev-cli-windows-x86_64.zip' : 'icepick-cli-0.5.0-windows-x86_64.zip';
  const powershell = 'irm '+root+zip+' -OutFile '+app+'.zip; Expand-Archive '+app+'.zip -DestinationPath .\\'+app;
  const cli = {
    mac:['Copy macOS CLI command', 'brew install '+brew],
    windows:['Copy Windows CLI command', powershell],
    linux:['Copy Linux CLI command', 'curl -fsSL '+installers+'install-cli.sh | bash']
  };
  const commands = [
    ['Copy Homebrew cask command', 'brew install --cask '+brew],
    ['Copy macOS install command', 'curl -fsSL '+installers+'install-mac.sh | bash'],
    ...Object.values(cli)
  ];
  const download = page.locator('#download');
  assert.equal(await page.locator('#desktop, #cli-only, #download input, #download [role=radiogroup]').count(),0);
  const desktop = download.getByRole('group',{name:'Desktop + CLI',exact:true});
  const standalone = download.getByRole('group',{name:'CLI only',exact:true});
  assert.ok(await desktop.isVisible() && await standalone.isVisible());
  assert.equal(await desktop.locator('article[data-os]').count(),3);
  assert.deepEqual(await desktop.locator('p').allInnerTexts(),['Run bin/icepick-app.']);
  assert.equal(await standalone.locator('.fine').innerText(),'On a headless server, run icepick serve.');
  const links = desktop.getByRole('link',{name:/^Download Desktop with CLI for /});
  const files = await links.evaluateAll(links => links.map(a => a.href));
  assert.equal(files.length,4);
  assert.ok(files.every(url => url.startsWith(root) && !url.includes('cli-')));
  assert.equal(await download.locator('.standalone a').count(),0);
  assert.doesNotMatch(await standalone.textContent(),/\.tar\.gz/);
  for (const [os,[label,text]] of Object.entries(cli)) {
    const shell = standalone.locator('.shell[data-os='+os+']');
    assert.equal(await shell.locator('code:visible').textContent(),text);
    assert.equal(await shell.locator('button.copy').getAttribute('aria-label'),label);
    assert.equal(await shell.locator('[role=status]').count(),1);
  }
  assert.equal(await page.locator('#source, #top .shell').count(),0);
  assert.ok((await page.locator('a[href*="github.com"]').evaluateAll(links => links.map(a => a.href))).every(url => url.startsWith(root)));
  assert.doesNotMatch(await page.content(),/http:\/\/localhost:|\.invalid/i);
  assert.deepEqual(await download.locator('h3:visible').allTextContents(),['Desktop + CLI','macOS desktop','CLI only']);
  assert.deepEqual(await download.locator('.shell code:visible').allTextContents(),commands.map(([,text]) => text));
  assert.equal(await download.locator('.copy:visible').count(),js ? commands.length : 0);
  const overflow = await page.locator('#download, #download .platforms, #download .shell, #download code').evaluateAll(
    nodes => nodes.filter(n => n.scrollWidth > n.clientWidth + 1).map(n => n.textContent));
  assert.deepEqual(overflow,[]);
  await shot(path+'-downloads','#download');
  if (js) for (const [name,text] of commands) await copyCommand(page,name,text);
}

async function workflow(page, shot) {
  assert.equal(await page.locator('#app input, #app button, #app figcaption p').count(),0);
  assert.equal(await page.locator('#app .frame:visible').count(),2);
  assert.deepEqual(await page.locator('#app h3:visible').allInnerTexts(),['Choose a GPU','Manage a live session']);
  assert.deepEqual(await page.locator('.transcript code:visible').allInnerTexts(),
    ['icepick connect lium','icepick offers','icepick up --effort high','icepick status','icepick log','icepick down']);
  const narrow = page.viewportSize().width < 620;
  for (const stage of ['offers','session']) {
    const [source,width,height,ratio] = await page.locator('#app .frame.'+stage+' img').evaluate(async img => {
      img.scrollIntoView({block:'center'});
      await img.decode();
      const rect = img.getBoundingClientRect();
      return [img.currentSrc,img.naturalWidth,img.naturalHeight,rect.width / rect.height];
    });
    assert.ok(source.includes(stage === 'session' ? (narrow ? '/narrow-ready.' : '/mac.') : (narrow ? '/narrow.' : '/choose.')));
    assert.deepEqual([width,height],narrow ? [960,786] : [1680,1120]);
    assert.ok(Math.abs(ratio - width/height) < .001);
  }
  assert.ok(await page.locator('#app').evaluate(el => el.scrollWidth <= el.clientWidth));
  if (page.viewportSize().width > 780) {
    const [left,right] = await page.locator('.transcript div:first-of-type').evaluateAll(rows => rows.map(el => el.offsetTop));
    assert.equal(left,right);
  }
  await shot('app','#app');
}

async function race(page, speed, baseline) {
  await page.locator('#race').scrollIntoViewIfNeeded();
  await page.waitForFunction(() => document.querySelector('progress').value >= 100);
  const [a,b] = await page.locator('progress').evaluateAll(els => els.map(el => el.value));
  assert.ok(Math.abs(a/speed - b/baseline) < .02, [a,b].join(" vs "));
  assert.ok((await page.innerText('#race')).includes(speed+' tok/s'));
}

async function hardware(page, shot) {
  await page.locator('#hardware').scrollIntoViewIfNeeded();
  const cards = page.locator('.gpus label');
  const names = ['RTX 5090','RTX 3090','RTX PRO 4000','RTX PRO 4500','RTX 4090'];
  const typical = ['$0.40–$0.69','$0.16–$0.25','$0.23–$0.30','$0.34–$0.48','$0.31–$0.35'];
  assert.equal(await cards.count(), names.length);
  assert.equal(await page.innerText('.pricing div:first-child dt'),'Per 1M output tokens (code)');
  assert.deepEqual(await page.locator('.fit dt').allInnerTexts(),['Format','Max context']);
  assert.equal(await page.innerText('.pricing div:last-child dt'),'Observed $/hr');
  assert.match(await page.innerText('#hardware .estimate p'),/Qwen4 speeds are sustained code on all five\./);
  for (const [model, speeds, prices, rates, best] of [
    ['muse',['510','260','171','275','313'],['0.22','0.19','0.37','0.34','0.28'],['0.40','0.18','0.23','0.34','0.32'],[]],
    ['qwen',['600','264','314','444','324'],['0.19','0.19','0.20','0.21','0.27'],['0.40','0.18','0.23','0.34','0.32'],[0,1]]
  ]) {
    await page.click('[for=compare-'+model+']');
    assert.equal(await page.locator('.gpus small:visible').count(),best.length);
    for (const idx of best) assert.equal(await cards.nth(idx).locator('small:visible').innerText(),'Lowest $/1M');
    assert.deepEqual(await cards.locator('b').allInnerTexts(),prices.map(n => '$'+n+'/1M'));
    for (const [i,name] of names.entries()) {
      await cards.nth(i).click();
      const large = i === 0 || i === 3, blackwell = i !== 1 && i !== 4;
      assert.equal(await page.innerText('.explorer .readout strong'),name);
      const gauges = page.locator('.explorer .gauge:visible .rate b');
      assert.deepEqual(await gauges.allInnerTexts(),i ? [speeds[i], speeds[0]] : [speeds[i]]);
      assert.equal(await page.innerText('#million'),'$'+prices[i]+' at $'+rates[i]+'/hr');
      assert.equal(await page.innerText('#typical'),typical[i]);
      const muse = model === 'muse';
      const format = muse ? (blackwell ? 'NVFP4T' : 'INT4-Q4_K') : (large ? 'UD-Q4_K_XL' : 'UD-Q3_K_XL');
      assert.equal(await page.innerText('#format'),format);
      assert.equal(await page.innerText('#context'),muse ? large ? '262K' : '131K' : large ? '131K' : '65K');
      assert.ok(await page.locator('#hardware').evaluate(el => el.scrollWidth <= el.clientWidth));
      if (model === 'qwen' && i === 2) await shot('qwen-hardware','.explorer');
    }
  }
  await page.press('[name=gpu]:checked','ArrowUp');
  assert.equal(await page.innerText('.explorer .readout strong'),'RTX PRO 4500');
  await page.click('#hardware a[href="#price"]');
  assert.ok(page.url().endsWith('#price'));
  assert.equal(await page.innerText('.total b'),'$40.80');
}

async function bill(page) {
  for (const [rate, monthly, muse, qwen] of [
    ['0.18','21.60',260,264],['0.23','27.60',171,314],['0.32','38.40',313,324],['0.34','40.80',275,444],
    ['0.40','48.00',510,600],['0.45','54.00',510,600],['0.69','82.80',510,600],['1.39','166.80',510,600]
  ]) {
    await page.locator('.rates label').filter({has:page.locator('[value="'+rate+'"]')}).click();
    assert.equal(await page.innerText('#rate'),'$'+rate);
    assert.equal(await page.innerText('.total b'),'$'+monthly);
    assert.deepEqual(await page.locator('.cost span').allInnerTexts(),[muse,qwen].map(n => n+' tok/s'));
    assert.deepEqual(await page.locator('.cost b').allInnerTexts(),
      [muse,qwen].map(speed => '$'+(Number(rate)*1e6/(speed*3600)).toFixed(2)));
    assert.equal(await page.isVisible('#rate-note'),false);
    for (const h of [0, 8, 24, 4]) {
      await page.locator('#hours').fill(String(h));
      assert.equal(await page.innerText('.hours output'),String(h));
      assert.equal(await page.innerText('.total b'),'$'+(h*30*Number(rate)).toFixed(2));
    }
  }
  await page.press('#hours','ArrowLeft');
  assert.equal(await page.innerText('#runtime'),'105');
  assert.equal(await page.innerText('.total b'),'$145.95');
}

async function interactions(page, shot) {
  assert.ok(await page.isChecked('#muse') && await page.isChecked('#compare-muse'));
  const narrow = page.viewportSize().width <= 740;
  assert.deepEqual(await page.locator('nav > a:visible').allInnerTexts(),
    narrow ? ['Download'] : ['App','Download','Speed','Privacy','Pricing']);
  await page.click('nav > a[href="#download"]');
  assert.ok(page.url().endsWith('#download'));
  assert.ok(!await page.isVisible('#race'));
  const readings = async expected => {
    const text = (await page.innerText('#results')).replace(/\s+/g,' ');
    assert.doesNotMatch(text,/13\/14/);
    for (const part of ['Icepick','Default llama.cpp',...expected]) assert.ok(text.includes(part),text);
  };
  await readings(['510 tok/s','90 tok/s','5.7×','12,100 tok/s','0/64','64 ms']);
  await workflow(page,shot);
  await page.click('[for=qwen]');
  await readings(['546 tok/s','192 tok/s','2.8×','21,700 tok/s','2/208','30 ms']);
  assert.ok(await page.isChecked('#compare-qwen'));
  assert.equal(await page.locator('.gpus small:visible').count(),2);
  await page.click('#speed summary');
  assert.ok(await page.isVisible('#race'));
  assert.match(await page.innerText('#work'),/2,073/);
  assert.match(await page.innerText('#race'),/546 tok\/s/);
  await page.click('[for=muse]');
  assert.ok(await page.isChecked('#muse'));
  assert.equal(await page.locator('.gpus small:visible').count(),0);
  // Reduced motion shows both complete samples immediately, including after changing models.
  assert.deepEqual(await page.locator('progress').evaluateAll(els => els.map(el => el.value)),[900,900]);
  await shot('race','#race');
  assert.ok(await page.locator('#speed').evaluate(el => el.scrollWidth <= el.clientWidth));
  await shot('speed','#speed');
  await page.click('#speed summary');
  await page.click('#benchmarks details:last-child summary');
  assert.ok(await page.isVisible('.engine'));
  assert.match(await page.innerText('.engine'),/downloaded 37\.1 GB of Qwen4 files in 43 seconds\./);
  await page.click('#benchmarks details:last-child summary');
  await hardware(page, shot);
  await bill(page);
  await page.getByText('When does billing stop?',{exact:true}).click();
  assert.match(await page.innerText('#questions details:last-child p'),/Auto-stop needs your computer awake/);
  for (let i = 0; i < 2; i++) {
    await page.goto(new URL('#questions',page.url()).href);
    await page.goto(new URL('#sent',page.url()).href);
    await page.waitForSelector('#sent[open]');
    await page.click('#sent summary');
    await page.waitForSelector('#sent:not([open])');
  }
  await page.reload();
  await page.waitForSelector('#sent[open]');
  if (page.viewportSize().width < 740) {
    await page.click('.menu summary');
    await page.click('.menu a[href="#providers"]');
    assert.ok(page.url().endsWith('#providers'));
    assert.equal(await page.getAttribute('.menu','open'),null);
  }
}

// Some headless drivers accept draws but present a blank canvas. Read the center of the composited field.
async function checkPixels(page) {
  const rect = await page.locator('.field').boundingBox();
  const clip = {x:rect.x + rect.width/2 - 80, y:rect.y + rect.height/2 - 60, width:160, height:120};
  const png = await page.screenshot({clip});
  const lit = await page.evaluate(async src => {
    const image = new Image();
    image.src = src;
    await image.decode();
    const ctx = document.createElement('canvas').getContext('2d');
    ctx.drawImage(image,0,0);
    const pixels = ctx.getImageData(0,0,image.width,image.height).data;
    let count = 0;
    for (let i = 2; i < pixels.length; i += 4) if (pixels[i] > 120) count++;
    return count;
  }, 'data:image/png;base64,' + png.toString('base64'));
  assert.ok(lit > 100, 'Expected visible particles in the middle of the field');
}

async function motion(page, shot) {
  await page.waitForSelector('.field.live');
  await page.locator('.loader').waitFor({state:'hidden'});
  await checkPixels(page);
  assert.equal(await page.getAttribute('.field','data-particles'),'112243');
  const {width,height} = page.viewportSize();
  assert.deepEqual(await page.evaluate(() => [...new Set(window.projections)]),[0]);
  await shot('stock');
  for (const target of [1,0]) {
    await page.evaluate(() => { window.projections.length = 0; });
    if (target) await page.click('[for=abliterate]');
    else await page.press('#abliterate','Space');
    assert.equal(await page.isChecked('#abliterate'),!!target);
    await page.waitForFunction(value => window.projections.at(-1) === value,target);
    const values = await page.evaluate(() => window.projections);
    assert.ok(values.some(v => v > 0 && v < 1));
    assert.deepEqual(values,values.toSorted((a,b) => target ? a-b : b-a));
    await checkPixels(page);
    await shot(target ? 'abliterated' : 'restored');
  }
  await page.mouse.move(width*.32,height*.44);
  await page.mouse.move(width*.59,height*.5,{steps:9});
  await shot('wake');
  await page.mouse.click(width*.59,height*.5);
  await page.waitForTimeout(165);
  await shot('pulse');
  await page.click('#speed summary');
  await race(page,510,90);
  await page.click('[for=qwen]');
  await race(page,546,192);
}

try {
  for (const size of [[1440,900],[1280,800],[820,900],[390,844]]) {
    for (const mode of ['off','none','reduce']) await test(production,size,mode,still);
    for (const site of [production,staging]) {
      for (const mode of ['off','reduce']) {
        await test(site,size,mode,async function downloads(page,shot) {
          await packages(page,shot,site === staging,mode !== 'off');
        });
      }
    }
    await test(production,size,'reduce',interactions);
    await test(staging,size,'reduce',interactions);
    if (gpu) {
      for (const mode of ['webgpu','webgl2']) {
        await test(production,size,mode,async (page,shot) => {
          await motion(page,shot);
          assert.equal(await page.getAttribute('.field','data-renderer'),mode);
        });
      }
    }
  }
  for (const [who,file,os] of [
    [{platform:'macOS',arch:'arm'},'Icepick-0.5.0-mac-arm64.dmg','mac'],
    [{platform:'macOS',arch:'x86'},'Icepick-0.5.0-mac-x86_64.dmg','mac'],
    [{nav:'MacIntel'},null,'mac'],[{nav:'MacIntel',touch:5},null,null],
    [{platform:'macOS',arch:'arm',touch:5},null,null],
    [{platform:'Windows',arch:'x86'},'icepick-0.5.0-windows-x86_64.zip','windows'],
    [{nav:'Linux x86_64'},'icepick-0.5.0-linux-x86_64.tar.gz','linux']
  ]) {
    await test(production,[1280,800],'reduce',async function download(page) {
      const link = file ? releases+'download/v0.5.0/'+file : '#download';
      assert.deepEqual(await page.locator('[data-get]').evaluateAll(els => els.map(el => el.getAttribute('href'))),[link,link]);
      assert.deepEqual(await page.locator('.detected').evaluateAll(els => els.map(el => el.dataset.os)),os?[os,os]:[]);
    },who);
  }
  for (const mode of ['off','reduce']) {
    await test(staging,[390,844],mode,async function dev(page) {
      const link = mode === 'off' ? '#download' : releases+'download/dev/icepick-dev-linux-x86_64.tar.gz';
      for (const path of ['/buy','/buy/','/buy/index.html','/buy/#old']) {
        await page.goto(staging.url+path);
        assert.equal(new URL(page.url()).pathname,'/');
        assert.equal(await page.innerText('.test'),'Test version');
        assert.equal(await page.getAttribute('#top [data-get]','href'),link);
      }
    },{nav:'Linux x86_64'});
  }
  for (const size of [[1440,900],[1280,800],[820,900],[390,844]]) {
    const page = await browser.newPage({viewport:{width:size[0],height:size[1]}});
    const errors = [], requested = [];
    page.on('console', m => { if (m.type() === 'error' || /content security policy/i.test(m.text())) errors.push(m.text()); });
    page.on('pageerror', e => errors.push(e.message));
    page.on('request', req => requested.push(req.url()));
    let releaseCss, releaseField;
    const cssGate = new Promise(r => { releaseCss = r; });
    const fieldGate = new Promise(r => { releaseField = r; });
    await page.route(/\/style\.[a-f0-9]+\.css$/, async route => { await cssGate; await route.continue(); });
    await page.route(/\/field\.[a-f0-9]+\.js$/, async route => { await fieldGate; await route.continue(); });
    try {
      await page.goto(production.url + '/', {waitUntil:'commit'});
      await page.waitForSelector('.loader', {state:'attached'});
      const early = await page.evaluate(() => ({
        htmlBg:getComputedStyle(document.documentElement).backgroundColor,
        bodyBg:getComputedStyle(document.body).backgroundColor,
        starting:document.documentElement.classList.contains('starting'),
        loaderDisplay:getComputedStyle(document.querySelector('.loader')).display,
        cssMedia:document.getElementById('below-css')?.media,
        appTitle:document.querySelector('#app-title svg').getBoundingClientRect().height,
        scrollWidth:document.documentElement.scrollWidth,
      }));
      assert.equal(early.htmlBg, 'rgb(5, 7, 17)');
      assert.equal(early.bodyBg, 'rgb(5, 7, 17)');
      assert.equal(early.starting, true);
      assert.equal(early.loaderDisplay, 'block');
      assert.equal(early.cssMedia, 'print');
      assert.equal(early.scrollWidth, size[0]);
      assert.ok(early.appTitle > 0 && early.appTitle <= 68);
      assert.equal(await page.isChecked('#abliterate'),false);
      assert.ok(await page.locator('.loader').evaluate(el => el.getAnimations({subtree:true}).length > 0));
      await page.waitForTimeout(1100);
      assert.equal(await page.evaluate(() => document.documentElement.classList.contains('starting')), true);
      assert.ok(!requested.some(u => /(?:stock|abliterated)\./.test(u)), 'no still during field download');
      releaseCss();
      releaseField();
      await page.waitForFunction(() => document.getElementById('below-css')?.media === 'all');
      assert.deepEqual(errors, []);
      console.log(size[0], 'anti-flashbang-and-loader');
    } finally {
      await page.close();
    }
  }
} finally {
  await browser.close();
  production.close();
  staging.close();
}
