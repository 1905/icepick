"""Build the self-contained landing page and matching server headers. Requires Python 3.11 and Node."""
import argparse
import base64
import gzip
import hashlib
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

SITE = Path(__file__).resolve().parent
LANDING = SITE / 'landing'
SHARED = SITE / 'shared'
ASSET = r'[a-z0-9_-]+\.[0-9a-f]{10}\.(css|js|woff2|webp|avif|svg|png)'


def stop(reason):
    sys.exit(f'FAILED: {reason}')


def fill(text, **values):
    names = set(re.findall(r'\{\{(\w+)\}\}', text))
    if names != values.keys():
        stop(f'Template and values differ: {sorted(names ^ values.keys())}')
    result = re.sub(r'\{\{(\w+)\}\}', lambda m: str(values[m[1]]), text)
    if '{{' in result:
        stop('Unfilled template')
    return result


def request(url, method='GET', headers=None):
    req = urllib.request.Request(url, method=method, headers={'User-Agent': 'icepick-site-build', **(headers or {})})
    return urllib.request.urlopen(req, timeout=20)


def release(repo, token, tag=None):
    """Read one GitHub release. A private repository answers only with a token."""
    path = f'tags/{tag}' if tag else 'latest'
    try:
        with request(f'https://api.github.com/repos/{repo}/releases/{path}',
                     headers={'Authorization': f'Bearer {token}', 'Accept': 'application/vnd.github+json'}) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        with error:
            stop(f'GitHub release {tag or "latest"} of {repo}: {error}')


def full_release(version):
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', version):
        stop(f'{version!r} is not a full release')
    return version


def settings(args):
    config = json.loads((SITE / f'config/{args.environment}.json').read_text())
    repo = config['release_repo']
    token = not args.offline and (os.environ.get('GITHUB_TOKEN') or os.environ.get('GH_TOKEN'))
    desktop = [file for system in config['downloads'] for file in system['files']]
    files = desktop + [file for system in config['cli_downloads'] for file in system['files']]
    found = None
    if config['latest']:
        source = args.latest or config['latest'].replace('{release_repo}', repo)
        if args.version:
            version = args.version
        elif not re.match('https?://', source):
            version = json.loads(json.loads(Path(source).read_text())['list'])['version']
        elif args.offline:
            stop('--offline needs --latest <file> or --version')
        elif token and not args.latest:
            found = release(repo, token)
            version = found['tag_name'].removeprefix('v')
        else:
            with request(source) as response:
                version = json.loads(json.load(response)['list'])['version']
        tag = config['version'] = f'v{full_release(version)}'
    else:
        version, tag = '', 'icepick-dev'
        config['version'] = 'Icepick Dev'
    for file in files:
        file['link'] = file['link'].replace('{release_repo}', repo).replace('{version}', version)
    config['get'] = desktop[0]['link'] if len(desktop) == 1 else '#download'
    links = [file['link'] for file in files]
    for key in ('install', 'cli_install'):
        config[key] = config[key].replace('{release_repo}', repo)
        script = re.fullmatch(r'curl -fsSL (https://\S+) \| bash', config[key])
        if not script:
            stop('Unexpected installer command')
        links.append(script[1])
    if token:
        found = found or release(repo, token, tag)
        if found['tag_name'] != tag:
            stop(f'GitHub release {found["tag_name"]!r} of {repo} is not {tag}')
        missing = {link.rsplit('/', 1)[1] for link in links} - {file['name'] for file in found['assets']}
        if missing:
            stop(f'GitHub release {tag} of {repo} lacks {", ".join(sorted(missing))}')
    elif not args.offline:
        for url in links:
            with request(url, 'HEAD'):
                pass
    config['site_url'] = (args.site_url or config['site_url']).rstrip('/') + '/'
    if not config['test'] and not re.fullmatch(r'https://[A-Za-z0-9.-]+/([A-Za-z0-9._-]+/)*', config['site_url']):
        stop(f'{config["site_url"]!r} is not a public https address')
    return config


def platform(system, icon):
    key = system['system']
    label = 'macOS' if key == 'mac' else html.escape(system['name'])
    hint = '<p>Run <code>bin/icepick-app</code>.</p>' if key == 'linux' else ''
    buttons = []
    for file in system['files']:
        link = html.escape(file['link'], quote=True)
        cpu = file['cpu']
        arch = {'arm64': 'Apple Silicon', 'x86_64': 'Intel'}[cpu] if key == 'mac' else cpu
        extension = ''.join(Path(link).suffixes[-2:]) if link.endswith('.tar.gz') else Path(link).suffix
        buttons.append(f'<a class="action" data-cpu="{cpu}" href="{link}">'
                       f'<span class="sr">Download Desktop with CLI for {label} </span>{arch} <span>{extension}</span></a>')
    return (f'<article class="instrument" data-os="{key}"><div><h4>{icon}{label}</h4>'
            f'<div class="files">{"".join(buttons)}</div>{hint}</div></article>')


def titles(page):
    """Set the section titles in the same angular alphabet as the two original SVG headings."""
    letters = json.loads((SHARED / 'letters.json').read_text())
    used = {}

    def draw(match):
        x = 14
        uses = []
        for letter in match[1].upper():
            if letter == ' ':
                x += 24
                continue
            width, path = letters[letter]
            used[letter] = path
            uses.append(f'<use href="#l-{letter}" x="{x}"/>')
            x += width + 7
        return (f'<span class="sr">{match[1]}</span><svg aria-hidden="true" viewBox="0 0 {x - 7} 100" '
                f'fill="currentColor" fill-rule="evenodd"><g transform="skewX(-8)">{"".join(uses)}</g></svg>')

    rendered = re.sub(r'\{\{TITLE:([A-Za-z ]+)\}\}', draw, page)
    defs = ''.join(f'<path id="l-{k}" d="{used[k]}"/>' for k in sorted(used))
    return f'<svg class="sr" aria-hidden="true"><defs>{defs}</defs></svg>{rendered}' if defs else rendered


def benchmarks():
    data = json.loads((LANDING / 'muse.json').read_text())
    models = ('muse', 'qwen')
    tasks = {'python': 'Python', 'go': 'Go', 'prose': 'Prose', 'tool': 'Tool call', 'edit': 'Whole-file edit',
             'prompt': '25K prompt read', 'session': '12-step session'}
    rows, panes, values = [], [], {}
    for name in models:
        record = data[name]
        if record.keys() != tasks.keys() | {'follow_up', 'prompt_rate'}:
            stop(f'Unexpected benchmark data for {name}')
        app, base, factor = record['python']
        values.update({f'{name.upper()}_APP': app, f'{name.upper()}_BASE': base,
                       f'{name.upper()}_READ': f"{record['prompt_rate']:,}", f'{name.upper()}_FACTOR': f'{factor:.1f}×',
                       f'{name.upper()}_FOLLOW': record['follow_up']})
    for key, label in tasks.items():
        unit = 's' if key in ('prompt', 'session') else 'tok/s'
        cells = ['', '', '']
        for name in models:
            app, base, speedup = data[name][key]
            precision = '.2f' if key == 'prompt' else ','
            for i, value in enumerate((format(app, precision), format(base, precision), f'{speedup:.1f}×')):
                cells[i] += f'<span class="{name[0]}">{value}</span>'
        rows.append(f'<tr><th scope="row">{label} <small>{unit}</small></th>'
                    + ''.join(f'<td>{c}</td>' for c in cells) + '</tr>')
    for i, label in enumerate(('Icepick', 'Default llama.cpp')):
        rates = ''.join(f'<b class="{name[0]}">{data[name]["python"][i]}</b>' for name in models)
        panes.append(f'<div class="pane"><div>{label}<span>{rates} tok/s</span></div>'
                     '<pre aria-hidden="true"></pre><progress max="900" value="0" aria-label="Tokens written"></progress>'
                     '<div><span class="tokens"></span><span class="elapsed"></span></div></div>')
    return dict(values, WORKLOADS=''.join(rows), PANES=''.join(panes))


def hardware():
    data = json.loads((SITE / 'config/hardware.json').read_text())
    images = data['images']
    models = {'muse': 'Muse', 'qwen': 'Qwen4'}
    measured = data['gpus']
    by_name = {g['name']: g for g in measured}
    flagship = by_name['RTX 5090']
    providers = flagship['providers']

    def money(value):
        return f'${value:.2f}'

    def image_size(key):
        return f'{images[key]["mib"]} MiB'

    def typical(gpu):
        return '–'.join(map(money, gpu['typical']))

    def memory(gpu):
        return ' / '.join(map(str, gpu['vram'])) + ' GB'

    def row(gpu):
        detail = f'{gpu["bandwidth"]:,} GB/s'
        cells = [f'<th scope="row">{html.escape(gpu["name"])}<small>{gpu["sm"]} · {detail}</small></th>',
                 f'<td>{memory(gpu)}</td><td>{typical(gpu)}</td>']
        for model, label in models.items():
            fit = gpu[model]
            cells.append(f'<td data-model="{label}">{fit["format"]}<small>{fit["context"]}</small></td>')
            cells.append(f'<td>{fit["tps"]} tok/s<small>{money(fit["per_million"])}/1M</small></td>')
        return '<tr>' + ''.join(cells) + '</tr>'

    groups, choices, cards = [], [], []
    for key, image in images.items():
        gpus = [g for g in data['gpus'] if g['sm'] in image['targets']]
        rows = ''.join(map(row, gpus))
        groups.append(f'<tbody><tr class="arch"><th scope="rowgroup" colspan="7"><div>{html.escape(image["family"])}'
                      f'<code>{" / ".join(image["targets"])}</code><span>Image {key} · {image_size(key)}</span>'
                      f'</div></th></tr>{rows}</tbody>')

    entry = by_name['RTX 3090']
    for i, gpu in enumerate(measured):
        checked = ' checked' if gpu is entry else ''
        choices.append(f'<label><input type="radio" name="gpu" value="{i}"{checked}>'
                       f'<strong>{html.escape(gpu["name"])}<small hidden>Lowest $/1M</small></strong>'
                       f'<span>{memory(gpu)}</span><b></b></label>')
        card = dict(name=gpu['name'], typical=typical(gpu))
        for model in models:
            fit = gpu[model]
            card[model] = {k: fit[k] for k in ('format', 'context', 'tps', 'hourly', 'per_million')}
        cards.append(card)

    options = [(rate, i, provider) for i, gpu in enumerate(measured) for provider, rate in gpu['providers'].items()]
    rates, costs = [], []
    for rate, i, provider in sorted(options):
        gpu = measured[i]
        checked = ' checked' if gpu is flagship and provider == 'Lium' else ''
        rates.append(f'<label><input type="radio" name="rate" data-gpu="{i}" value="{rate:.2f}"{checked}>'
                     f'<strong>{html.escape(gpu["name"])}</strong><small>{html.escape(provider)}</small>'
                     f'<span>{money(rate)}</span></label>')
    for model, label in models.items():
        fit = flagship[model]
        costs.append(f'<div class="cost" data-model="{model}">{label} <span>{fit["tps"]} tok/s</span>'
                     f'<b>{money(fit["per_million"])}</b></div>')

    return dict(MATRIX=''.join(groups), GPU_CHOICES=''.join(choices), RATES=''.join(rates), COSTS=''.join(costs),
                MEASURED=data['measured'],
                MONTHLY=money(120 * providers['Lium']), LIUM_3090=money(entry['providers']['Lium']),
                PAIRED=flagship['qwen']['paired'], CODE=flagship['qwen']['tps'],
                LIUM=money(providers['Lium'])), cards


def minify_css(parts):
    """Strip CSS comments and unnecessary line breaks without disturbing calc() or media queries."""
    lines = []
    for part in parts:
        cleaned = re.sub(r'/\*.*?\*/', '', part, flags=re.S)
        for line in cleaned.splitlines():
            s = line.strip()
            if s:
                lines.append(s)
    out = []
    for line in lines:
        if out and not out[-1].endswith(('{', '}', ';', ':', ',', '(')) and not line.startswith(('}', ')', ';', ',')):
            out.append(' ')
        out.append(line)
    return ''.join(out).replace(';}', '}')


def minify_js(source):
    """Strip full-line comments and leading indentation while preserving newlines for ASI and shaders."""
    lines = []
    for line in source.splitlines():
        s = line.strip()
        if not s or s.startswith('//'):
            continue
        lines.append(s)
    return '\n'.join(lines)


def minify_html(source):
    """Collapse line indentation and prose line breaks while keeping word boundaries intact."""
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    out = []
    for line in lines:
        if out and out[-1].endswith('>') and line.startswith('<') and not out[-1].endswith(('</a>', '</span>', '</code>', '</b>', '</strong>', '</small>', '</kbd>')):
            out.append(line)
        elif out and not out[-1].endswith('>') and line.startswith('>'):
            out.append(line)
        else:
            if out:
                out.append(' ')
            out.append(line)
    return ''.join(out)


def loader_svg():
    """Project a compact inline particle constellation from the exact H9 field manifold for Frame 0 loading."""
    cols, rows = 416, 144
    col_x = [(i / (cols - 1) - 0.5) * 2.68 for i in range(cols)]
    bell = lambda v: math.exp(-v * v)
    r = [0.69 * bell(x / 0.022) + 0.31 * bell(x / 0.074) for x in col_x]
    norm = math.sqrt(sum(v * v for v in r))
    r = [v / norm for v in r]

    def project(x, z, w, lift):
        depth = 1.0 / (1.0 - 0.18 * z)
        y = (w + lift - 0.098 - 0.135 * z) * depth
        sx = (x + z * 0.102) * depth + y * 0.26
        sy = y * 1.69
        return round((sx + 1.0) * 125.0), round((1.0 - sy) * 50.0)

    def eval_row(j):
        z = 2.0 * j / (rows - 1) - 1.0
        vals = []
        dot = 0.0
        for i in range(cols):
            x = col_x[i]
            u = x + 0.12 * math.sin(2.9 * z + 2.0 * x)
            a = 0.235 * bell((u + 0.74) / 0.29) * bell((z - 0.13) / 0.87)
            b = 0.31 * bell((u - 0.67) / 0.245) * bell((z + 0.32) / 0.8)
            fold = 0.065 * math.sin(11.0 * u - 3.0 * z + 0.9 * math.sin(z * 5.0 + x * 4.0)) + 0.028 * math.cos(18.0 * x + 7.0 * z)
            base = a + b + (0.16 + 0.84 * min(1.0, abs(x) * 2.9)) * fold
            ridge = 0.32 * bell(z / 0.6) + 0.025 * math.sin(13.0 * z) + 0.044
            val = base + ridge * r[i] * norm
            vals.append(val)
            dot += val * r[i]
        return z, vals, dot

    def poly_path(pts):
        out = [f'M{pts[0][0]} {pts[0][1]}']
        cx, cy = pts[0]
        for x, y in pts[1:]:
            dx, dy = x - cx, y - cy
            if dx == 0 and dy == 0:
                continue
            out.append(f'l{dx}{"" if dy < 0 else " "}{dy}')
            cx, cy = x, y
        return ''.join(out)

    deep, mid, crest, ref, rays = [], [], [], [], []
    sample_is = list(range(0, cols, 36)) + [cols - 1]
    for j in (14, 34, 56, 78, 102, 130):
        z, vals, dot = eval_row(j)
        pts = []
        for i in sample_is:
            x = col_x[i]
            w = vals[i] - dot * r[i]
            lift = 0.022 * (math.sin(6.0 * x + 4.0 * z) + 0.55 * math.sin(15.0 * x - 5.0 * z))
            pts.append(project(x, z, w, lift))
        (deep if z > 0.25 else mid if z > -0.3 else crest).append(poly_path(pts))

    for j in (16, 52, 88, 122):
        z, vals, dot = eval_row(j)
        rpts = []
        for i in range(188, 229, 7):
            x = col_x[i]
            comp = dot * r[i]
            if comp > 0.008:
                lift = 0.022 * (math.sin(6.0 * x + 4.0 * z) + 0.55 * math.sin(15.0 * x - 5.0 * z))
                rw = comp * 0.42 + (0.232 + 0.036 * z)
                rx = x * 0.68 + 0.098 * z + comp * 0.21
                rpts.append(project(rx, 0.07 * z, rw, lift * 0.36))
        if len(rpts) >= 2:
            ref.append(poly_path(rpts))
        if -0.82 <= z <= 0.82:
            p1 = project(z * 0.098, 0.07 * z, -0.05 - z * 0.051, 0)
            p2 = project(z * 0.098, 0.07 * z, 0.23 + z * 0.036, 0)
            rays.append(f'M{p1[0]} {p1[1]}L{p2[0]} {p2[1]}')

    seed, sparks = 542, []
    for _ in range(12):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        rx = seed / 4294967296.0
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        ry = seed / 4294967296.0
        sparks.append((round(6 + rx * 238), round(22 + ry * 54)))
    sparks.sort()
    spark_d, cx, cy = [], 0, 0
    for idx, (x, y) in enumerate(sparks):
        if idx == 0:
            spark_d.append(f'M{x} {y}h0')
        else:
            dx, dy = x - cx, y - cy
            spark_d.append(f'm{dx}{"" if dy < 0 else " "}{dy}h0')
        cx, cy = x, y

    return (
        '<svg class="loader" viewBox="0 0 250 100" preserveAspectRatio="none" aria-hidden="true">'
        '<defs>'
        '<radialGradient id="lc"><stop offset="0" stop-color="#6cfcff" stop-opacity=".22"/>'
        '<stop offset="1" stop-color="#050711" stop-opacity="0"/></radialGradient>'
        '<radialGradient id="lv"><stop offset="0" stop-color="#a282ff" stop-opacity=".36"/>'
        '<stop offset="1" stop-color="#050711" stop-opacity="0"/></radialGradient>'
        '</defs>'
        '<g class="lg">'
        '<ellipse cx="54" cy="54" rx="62" ry="22" fill="url(#lc)"/>'
        '<ellipse cx="199" cy="46" rx="59" ry="25" fill="url(#lc)"/>'
        '<ellipse cx="131" cy="36" rx="30" ry="14" fill="url(#lv)"/>'
        '</g>'
        '<g fill="none" stroke-linecap="round">'
        f'<path class="lb" stroke="#6450eb" stroke-width=".55" stroke-dasharray=".05 1.7" d="{"".join(deep)}"/>'
        f'<path class="lm" stroke="#36d6f6" stroke-width=".58" stroke-dasharray=".05 1.4" d="{"".join(mid)}"/>'
        f'<path class="lc" stroke="#8ffeff" stroke-width=".62" stroke-dasharray=".05 1.3" d="{"".join(crest)}"/>'
        f'<path class="lp" stroke="#a6ffff" stroke-width=".6" d="{"".join(spark_d)}"/>'
        f'<g class="lr"><path stroke="#a282ff" stroke-opacity=".28" stroke-width=".25" stroke-dasharray=".3 1.3" d="{"".join(rays)}"/>'
        f'<path stroke="#c4a6ff" stroke-width=".6" stroke-dasharray=".05 1.1" d="{"".join(ref)}"/></g></g>'
        '</svg>'
    )


FAQ = [
    ('sent', 'Does Icepick phone home?',
     'Only to check GitHub Releases for app updates. The rented GPU pulls the engine and weights straight from Hugging Face.'),
    ('', 'What does Abliterate do?',
     'It’s an interactive demo of removing the refusal direction from model weights. '
     'Both models already ship uncensored, though they can still occasionally refuse.'),
    ('', 'Which model should I start with?',
     'Pick Muse for longer conversations (double the context) or Qwen4 for faster prompt reading and prose.'),
    ('', 'Do I need a GPU in my computer?',
     'No. The model runs on the NVIDIA GPU you rent. Pick a nearby region for lower latency.'),
    ('', 'When does billing stop?',
     'When the GPU is released. Press Stop GPU, run icepick down, or let idle auto-stop and the hard stop limit end it. '
     'Auto-stop needs your computer awake, so check your provider dashboard if the connection drops.')
]


def questions():
    rows = []
    for anchor, question, answer in FAQ:
        attr = f' id="{anchor}"' if anchor else ''
        rows.append(f'<details{attr}><summary>{html.escape(question)}</summary><p>{html.escape(answer)}</p></details>')
    return ''.join(rows)


def metadata(config, picture, starting_rate):
    title = 'Icepick — Free Desktop App & CLI for Private Uncensored LLMs'
    description = ('Free desktop app & CLI for macOS, Windows and Linux. Run uncensored Muse & Qwen4 on rented NVIDIA GPUs '
                   f'from {starting_rate}/hr. Encrypted SSH tunnel. No prompt logs.')
    head = f'<title>{html.escape(title)}</title><meta name="description" content="{html.escape(description)}">'
    if config['test']:
        return head + '<meta name="robots" content="noindex">'
    home = config['site_url']
    image = home + picture('og.png')
    alt = 'Icepick desktop app and CLI for macOS, Windows and Linux with the GPU dashboard.'
    head += f'<link rel="canonical" href="{home}">'
    shared = {'title': title, 'description': description, 'image': image, 'image:alt': alt}
    og = {'type': 'website', 'site_name': 'Icepick', 'url': home, **shared, 'image:width': '1200', 'image:height': '630'}
    twitter = {'card': 'summary_large_image', **shared}
    for attr, prefix, fields in [('property', 'og', og), ('name', 'twitter', twitter)]:
        head += ''.join(f'<meta {attr}="{prefix}:{key}" content="{html.escape(value)}">' for key, value in fields.items())

    app = {'@type': 'SoftwareApplication', 'name': 'Icepick', 'applicationCategory': 'DeveloperApplication',
           'operatingSystem': ['macOS', 'Windows', 'Linux'], 'softwareVersion': config['version'].removeprefix('v'),
           'url': home, 'downloadUrl': home + '#download', 'image': image, 'description': description,
           'offers': {'@type': 'Offer', 'price': '0', 'priceCurrency': 'USD'}}
    faq = {'@type': 'FAQPage', 'mainEntity': [
        {'@type': 'Question', 'name': question, 'acceptedAnswer': {'@type': 'Answer', 'text': answer}}
        for _, question, answer in FAQ
    ]}
    graph = json.dumps({'@context': 'https://schema.org', '@graph': [app, faq]}, ensure_ascii=False, separators=(',', ':'))
    return head + '<script type="application/ld+json">' + graph.replace('<', r'\u003c') + '</script>'


def command(label, text, copy, system=None):
    attr = f' data-os="{system}"' if system else ''
    script = re.sub(r'(//[^/]+)/', r'\1<wbr>/', html.escape(text), count=1)
    if system == 'windows':
        script = script.replace('-DestinationPath', '<span>-DestinationPath</span>')
    return (f'<div class="shell"{attr}><span>{html.escape(label)}</span><code>{script}</code>'
            f'<button hidden class="copy" aria-label="Copy {copy} command" title="Copy">'
            '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 9H21V21H9ZM5 15H3V3H15V5"/></svg>'
            '</button><span role="status"></span></div>')


def landing(config, asset):
    def picture(name):
        return asset(name, (LANDING / name).read_bytes())

    def avif(stem, attrs=''):
        return f'<source {attrs}type="image/avif" srcset="{picture(stem + ".avif")}">'

    critical = []
    below = []
    preloads = []
    fonts = SITE / 'fonts/cut'
    manifest = json.loads((fonts / 'fonts.json').read_text())
    for key, family, weight in [('say', 'Hanken Grotesk', 650), ('type', 'JetBrains Mono', 600)]:
        content = (fonts / (key + '.woff2')).read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest[key]['sha256']:
            stop(f'Unexpected font bytes for {key}')
        font = asset(key + '.woff2', content)
        preloads.append(f'<link rel="preload" href="{font}" as="font" type="font/woff2" crossorigin>')
        critical.append(f'@font-face{{font-family:"{family}";src:url({font}) format("woff2");'
                        f'font-weight:400 {weight};font-display:swap}}')
    test = config['test']
    if test:
        critical.append((SHARED / 'test.css').read_text())
    critical.append((SHARED / 'base.css').read_text())
    abliterated_webp = picture('abliterated.webp')
    abliterated_avif = picture('abliterated.avif')
    critical.append(fill((LANDING / 'first.css').read_text(),
                         STOCK=picture('stock.webp'), STOCK_AVIF=picture('stock.avif'),
                         ABLITERATED=abliterated_webp, ABLITERATED_AVIF=abliterated_avif))
    critical_css = minify_css(critical)

    measurements = benchmarks()
    hardware_html, cards = hardware()
    rates = {k: v for k, v in measurements.items() if k.endswith(('_APP', '_BASE'))}
    below.append(fill((LANDING / 'style.css').read_text(), **rates))
    below.append((LANDING / 'privacy.css').read_text())
    below.append((LANDING / 'hardware.css').read_text())
    style = asset('style.css', minify_css(below).encode())

    systems = {s['system'] for s in config['downloads'] + config['cli_downloads']}
    icons = {key: (SHARED / (key + '.svg')).read_text().strip() for key in systems}

    app = 'icepick-dev' if test else 'icepick'
    windows_cli, = (file['link'] for system in config['cli_downloads'] if system['system'] == 'windows'
                    for file in system['files'] if file['cpu'] == 'x86_64')

    brew = f'1905/tap/{app}'
    powershell = rf'irm {windows_cli} -OutFile {app}.zip; Expand-Archive {app}.zip -DestinationPath .\{app}'
    cli_commands = (command('macOS · Homebrew', f'brew install {brew}', 'macOS CLI', 'mac')
                    + command('Windows · PowerShell', powershell, 'Windows CLI', 'windows')
                    + command('Linux · Bash', config['cli_install'], 'Linux CLI', 'linux'))
    mac_commands = (command('Homebrew (dev)' if test else 'Homebrew', f'brew install --cask {brew}', 'Homebrew cask')
                    + command('Install script', config['install'], 'macOS install'))

    narrow = 'media="(max-width:619px)" width="960" height="786" '
    page_template = minify_html((LANDING / 'page.html').read_text())
    body = fill(titles(page_template), **measurements, **hardware_html,
                ABLITERATED=abliterated_webp, ABLITERATED_AVIF=abliterated_avif, LOADER=loader_svg(),
                ROUTE=picture('route.svg'),
                BRAND=(SHARED / 'brand.svg').read_text().strip(),
                SYSTEMS=''.join(icons[s['system']] for s in config['downloads']),
                TEST=f'<p class="test">{html.escape(test)}</p>' if test else '',
                FAQ=questions(), VERSION=config['version'], GET=config['get'],
                DOWNLOADS=''.join(platform(s, icons[s['system']]) for s in config['downloads']),
                CLI_COMMANDS=cli_commands, MAC_COMMANDS=mac_commands,
                CHOOSE=picture('choose.webp'), MAC=picture('mac.webp'), CHOOSE_AVIF=avif('choose'), MAC_AVIF=avif('mac'),
                NARROW_AVIF=avif('narrow', narrow), NARROW_READY_AVIF=avif('narrow-ready', narrow))
    sample = json.loads((LANDING / 'answer.json').read_text())['content'].split('```python\n', 1)[1].split('```')[0]
    script = fill((LANDING / 'page.js').read_text(), ANSWER=json.dumps(sample), GPUS=json.dumps(cards, separators=(',', ':')))
    page = asset('page.js', minify_js(script).encode())
    field = asset('field.js', minify_js((LANDING / 'field.js').read_text()).encode())
    intro = minify_js((LANDING / 'intro.js').read_text())
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="color-scheme" content="dark"><meta name="theme-color" content="#050711">'
            f'{metadata(config, picture, hardware_html["LIUM_3090"])}'
            "<link rel=\"icon\" href=\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 56 56'%3E"
            "%3Cpath fill='%236cfcff' d='M2 41L25 17 36 17 19 51 22 28Z'/%3E"
            "%3Cpath fill='%23f4f7ff' d='M0 36L20 7 54 1 39 14 25 14Z'/%3E%3C/svg%3E\">"
            f'<style>{critical_css}</style>'
            f'<link rel="stylesheet" href="{style}" media="print" id="below-css">'
            f'<noscript><link rel="stylesheet" href="{style}"></noscript>'
            f'{"".join(preloads)}'
            f'<script defer src="{field}" id="field-js" fetchpriority="high"></script>'
            f'<script defer src="{page}"></script>'
            f'<script>{intro}</script>'
            f'</head><body>{body.strip()}</body></html>\n')


def headers(index, crawlers):
    scripts = re.findall(r'<script>(.*?)</script>', index, re.S)
    styles = re.findall(r'<style>(.*?)</style>', index, re.S)
    script_hashes = [base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() for s in scripts]
    style_hashes = [base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() for s in styles]
    style_src = "style-src 'self'" + ''.join(f" 'sha256-{h}'" for h in style_hashes)
    script_src = "script-src 'self'" + ''.join(f" 'sha256-{h}'" for h in script_hashes)
    policy = ("default-src 'none'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; "
              f"{style_src}; font-src 'self'; {script_src}")
    return {
        'index.html': {'Cache-Control': 'no-cache', 'Content-Security-Policy': policy, 'Referrer-Policy': 'no-referrer',
                       'X-Content-Type-Options': 'nosniff'},
        **{name: {'Cache-Control': 'public, max-age=3600', 'X-Content-Type-Options': 'nosniff'} for name in crawlers},
        'hashed': {'Cache-Control': 'public, max-age=31536000, immutable', 'X-Content-Type-Options': 'nosniff'}
    }


def nginx(rules):
    def add(name):
        return ''.join(f'\n    add_header {k} "{v}" always;' for k, v in rules[name].items())

    crawl = ''
    for name, mime in [('robots.txt', 'text/plain'), ('sitemap.xml', 'application/xml')]:
        if name in rules:
            crawl += f"""location = /{name} {{{add(name)}
    types {{ }}
    default_type {mime};
    charset utf-8;
}}
"""

    return f"""# Install with the matching www/ tree. Script and style hashes are specific to this build.
index index.html;
absolute_redirect off;
gzip_static on;
gzip_vary on;
location = /index.html {{{add('index.html')}
    charset utf-8;
}}
{crawl}location ~ "^/{ASSET}$" {{{add('hashed')}
    types {{ text/css css; text/javascript js; font/woff2 woff2; image/webp webp; image/avif avif; image/svg+xml svg;
            image/png png; }}
    charset utf-8;
    charset_types text/css text/javascript;
}}
# Preserve authentication before redirecting old links.
location ~ ^/buy(/|$) {{
    try_files /none @start;
}}
location @start {{
    return 302 /;
}}
location / {{
    try_files $uri $uri/ =404;
}}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('environment', choices=('staging', 'production'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--latest', help='Override release manifest with a file or URL')
    parser.add_argument('--version', help='Build this release X.Y.Z instead of the latest one')
    parser.add_argument('--site-url', help='Public address of the page, instead of site_url in the config')
    parser.add_argument('--offline', action='store_true', help='Skip link checks. Releases need --latest <file> or --version')
    args = parser.parse_args()
    out = args.out or SITE / 'dist' / args.environment
    www = out / 'www'
    files = {}

    def asset(name, content):
        stem, suffix = name.rsplit('.', 1)
        path = f'{stem}.{hashlib.sha256(content).hexdigest()[:10]}.{suffix}'
        if not re.fullmatch(ASSET, path):
            stop(f'Unsupported asset {path}')
        files[path] = content
        return path

    config = settings(args)
    index = landing(config, asset)
    if config['test']:
        crawlers = {'robots.txt': b'User-agent: *\nDisallow: /\n'}
    else:
        crawlers = {
            'robots.txt': f'User-agent: *\nAllow: /\nSitemap: {config["site_url"]}sitemap.xml\n'.encode(),
            'sitemap.xml': ('<?xml version="1.0" encoding="UTF-8"?>\n'
                            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                            f'<url><loc>{config["site_url"]}</loc></url></urlset>\n').encode()
        }
    files.update(crawlers)
    files['index.html'] = index.encode()
    if www.exists():
        shutil.rmtree(www)
    www.mkdir(parents=True)
    texts = []
    for name, data in files.items():
        path = www / name
        path.write_bytes(data)
        if path.suffix in ('.html', '.css', '.js', '.svg'):
            path.with_name(name + '.gz').write_bytes(gzip.compress(data, 9, mtime=0))
            texts.append(path)
    subprocess.run(['node', '-e', """
        const z = require('node:zlib'), fs = require('node:fs');
        for (const path of process.argv.slice(1)) {
          fs.writeFileSync(path + '.br', z.brotliCompressSync(fs.readFileSync(path)));
        }""", *texts], check=True)
    rules = headers(index, crawlers)
    (out / 'headers.json').write_text(json.dumps(rules, indent=1) + '\n')
    (out / 'nginx.conf').write_text(nginx(rules))
    for path in sorted(www.iterdir()):
        print(f'{path.stat().st_size:8,}  {path.name}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        stop(error)
