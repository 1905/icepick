'use strict';
{
const $ = (selector, root = document) => root.querySelector(selector);
const all = (selector, root = document) => [...root.querySelectorAll(selector)];
const reduced = matchMedia('(prefers-reduced-motion: reduce)');

const menu = $('.menu');
document.addEventListener('click', event => {
  if (!event.target.closest('.menu summary')) menu.open = false;
});
menu.addEventListener('keydown', event => {
  if (event.key === 'Escape') {
    menu.open = false;
    $('summary', menu).focus();
  }
});

function revealTarget() {
  const target = document.getElementById(location.hash.slice(1));
  const panel = target?.closest('details');
  if (panel) {
    panel.open = true;
    target.scrollIntoView();
  }
}
addEventListener('hashchange', revealTarget);
document.addEventListener('click', event => {
  if (location.hash && event.target.closest('a')?.getAttribute('href') === location.hash) revealTarget();
});

// The dock is the source of truth for both links and available architectures.
async function detectPlatform() {
  const desktop = all('.bundle [data-os]');
  const ua = navigator.userAgentData;
  const os = ua?.platform || navigator.platform;
  if (/Android|iPhone|iPad/i.test(navigator.userAgent) || (/^Mac/i.test(os) && navigator.maxTouchPoints > 1)) return;
  const key = /^Mac/i.test(os) ? 'mac' : /^Win/i.test(os) ? 'windows' : /^Linux/i.test(os) ? 'linux' : '';
  for (const card of all('[data-os]')) {
    if (card.dataset.os === key) card.classList.add('detected');
  }
  // The primary download always includes the desktop app. Keep a single Dev link intact.
  const card = desktop.find(el => el.dataset.os === key);
  if (!card || desktop.length === 1) return;
  let file;
  if (key === 'mac') {
    try {
      const hints = await ua?.getHighEntropyValues(['architecture']);
      const cpu = {arm:'arm64', x86:'x86_64'}[hints?.architecture];
      file = $('[data-cpu="' + cpu + '"]', card);
    } catch {
      // A Mac without architecture hints needs both options.
    }
  } else if (!/arm|aarch/i.test(os)) {
    file = $('[data-cpu="x86_64"]', card);
  }
  if (!file) return;
  for (const link of all('[data-get]')) {
    link.href = file.href;
    link.setAttribute('aria-label', file.textContent.trim());
  }
}
detectPlatform();

for (const button of all('.copy')) {
  const parent = button.parentNode;
  const code = $('code', parent);
  const status = $('[role=status]', parent);
  let timeout;
  button.hidden = false;
  button.addEventListener('click', async () => {
    clearTimeout(timeout);
    let ok = false;
    try {
      await navigator.clipboard.writeText(code.textContent);
      ok = true;
    } catch {
      const range = document.createRange(), selection = getSelection();
      range.selectNodeContents(code);
      selection.removeAllRanges();
      selection.addRange(range);
      try { ok = document.execCommand('copy'); } catch {}
      if (ok) selection.removeAllRanges();
    }
    status.textContent = ok ? 'Copied' : 'Selected for copying';
    timeout = setTimeout(() => {
      status.textContent = '';
    }, 1900);
  });
}

const route = $('#route');
new IntersectionObserver(([entry]) => {
  route.classList.toggle('running', entry.isIntersecting);
}).observe(route);

const cards = {{GPUS}};
const flagship = cards.find(card => card.name === 'RTX 5090');
const money = value => '$' + value.toFixed(2);
const hardware = $('#hardware');
const choices = all('.gpus label');
// Only Qwen4 has sustained coding rates across all five GPUs.
const bestQwen = Math.min(...cards.map(gpu => gpu.qwen.per_million));
function compare() {
  const model = $('[name=compare]:checked').value;
  const card = cards[$('[name=gpu]:checked').value];
  const fit = card[model], reference = flagship[model];
  choices.forEach((label, i) => {
    const price = cards[i][model].per_million;
    $('small', label).hidden = model !== 'qwen' || price !== bestQwen;
    $('b', label).textContent = money(price) + '/1M';
  });
  $('.explorer .readout strong').textContent = card.name;
  $('.explorer .baseline').hidden = card === flagship;
  for (const gauge of all('.explorer .gauge')) {
    const value = gauge.classList.contains('baseline') ? reference : fit;
    $('.rate b', gauge).textContent = value.tps;
    gauge.style.setProperty('--width', 100 * value.tps / reference.tps + '%');
  }
  $('#format').textContent = fit.format;
  $('#context').textContent = fit.context;
  $('#million').textContent = money(fit.per_million) + ' at ' + money(fit.hourly) + '/hr';
  $('#typical').textContent = card.typical;
}
hardware.addEventListener('change', compare);
compare();
$('.chooser', hardware).hidden = $('.explorer').hidden = false;

const controls = $('.controls');
const hours = $('#hours');
function calculate() {
  const h = +hours.value;
  const choice = $('[name=rate]:checked');
  const rate = +choice.value, card = cards[choice.dataset.gpu];
  $('.hours output').value = h;
  $('#runtime').textContent = h * 30;
  $('#rate').textContent = money(rate);
  $('.total b').textContent = money(h * rate * 30);
  for (const row of all('.cost')) {
    const speed = card[row.dataset.model].tps;
    $('span', row).textContent = speed + ' tok/s';
    $('b', row).textContent = money(rate * 1e6 / (3600 * speed));
  }
  const note = $('#rate-note');
  note.hidden = card.muse.hourly === card.qwen.hourly;
  note.textContent = note.hidden ? '' :
    'The Qwen4 test at ' + money(card.qwen.hourly) + '/hr cost ' + money(card.qwen.per_million) + ' per million.';
}
// Carry the card into the bill only when following the explorer’s link.
$('#hardware a[href="#price"]').addEventListener('click', () => {
  const gpu = $('[name=gpu]:checked').value;
  $('[name=rate][data-gpu="' + gpu + '"]').checked = true;
  calculate();
});
controls.addEventListener('input', calculate);
calculate();
controls.hidden = false;

// Advance by elapsed time so dropped frames don't slow the simulation.
const sample = {{ANSWER}};
const race = $('#race');
const panes = all('.pane').map(el => ({
  pre:$('pre', el), progress:$('progress', el), tokens:$('.tokens', el), elapsed:$('.elapsed', el),
  rates:{muse:+$('.m', el).textContent, qwen:+$('.q', el).textContent}
}));
let frame, start, inView = false, finished = false;
let model = $('[name=model]:checked').value;
function render(seconds) {
  finished = true;
  for (const pane of panes) {
    const speed = pane.rates[model], total = pane.progress.max;
    const n = Math.min(total, Math.floor(seconds*speed));
    if (n < total) finished = false;
    pane.pre.textContent = sample.slice(0, Math.floor(sample.length*n/total));
    pane.pre.scrollTop = pane.pre.scrollHeight;
    pane.progress.value = n;
    pane.tokens.textContent = n + ' tokens';
    pane.elapsed.textContent = (n/speed).toFixed(2) + ' s';
  }
}
function step(time) {
  start ??= time;
  render((time-start)/1000);
  if (!finished) frame = requestAnimationFrame(step);
}
function play() {
  cancelAnimationFrame(frame);
  if (!$('#speed').open) return;
  if (reduced.matches) return render(Infinity);
  start = null;
  render(0);
  if (inView) frame = requestAnimationFrame(step);
}
// Keep the comparison and the simulation on the same model.
for (const input of all('[name=model], [name=compare]')) {
  input.addEventListener('change', () => {
    model = input.value;
    $('#' + model).checked = $('#compare-' + model).checked = true;
    compare();
    play();
  });
}
$('#speed').addEventListener('toggle', play);
$('#playback').hidden = false;
reduced.addEventListener('change',play);
race.hidden = false;
revealTarget();
play();
new IntersectionObserver(([entry]) => {
  inView = entry.intersectionRatio >= .15;
  cancelAnimationFrame(frame);
  if (inView && !finished && $('#speed').open) frame = requestAnimationFrame(step);
}, {threshold:.15}).observe(race);
}
