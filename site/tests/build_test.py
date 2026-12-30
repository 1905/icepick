"""Offline checks of both website builds, including the complete server policy."""
import base64
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import xml.etree.ElementTree as ET
from argparse import Namespace
from html.parser import HTMLParser
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

SITE = Path(__file__).resolve().parent.parent
LATEST = SITE / 'tests/latest.json'
REPO = '1905/icepick'
RELEASES = f'https://github.com/{REPO}/releases/'
API = f'https://api.github.com/repos/{REPO}/releases/'
UUID = 'f1111111-2222-4333-8444-555555555555'
HOME = 'https://geticepick.app/'
FILES = {'production': RELEASES + 'download/v0.5.0/', 'staging': RELEASES + 'download/icepick-dev/'}
INSTALLERS = {'production': RELEASES + 'latest/download/', 'staging': RELEASES + 'download/icepick-dev/'}
PACKAGES = {
    'production': {
        'bundle': ['Icepick-0.5.0-mac-arm64.dmg', 'Icepick-0.5.0-mac-x86_64.dmg',
                   'icepick-0.5.0-windows-x86_64.zip', 'icepick-0.5.0-linux-x86_64.tar.gz'],
        'standalone': ['icepick-cli-0.5.0-mac-arm64.tar.gz', 'icepick-cli-0.5.0-mac-x86_64.tar.gz',
                       'icepick-cli-0.5.0-windows-x86_64.zip', 'icepick-cli-0.5.0-linux-x86_64.tar.gz']
    },
    'staging': {
        'bundle': ['Icepick-Dev-arm64.dmg', 'Icepick-Dev.dmg',
                   'icepick-dev-windows-x86_64.zip', 'icepick-dev-linux-x86_64.tar.gz'],
        'standalone': ['icepick-dev-cli-mac-arm64.tar.gz', 'icepick-dev-cli-mac-x86_64.tar.gz',
                       'icepick-dev-cli-windows-x86_64.zip', 'icepick-dev-cli-linux-x86_64.tar.gz']
    }
}
ASSET = r'[a-z0-9_-]+\.[0-9a-f]{10}\.\w+'
SCREENSHOTS = {
    'choose.avif': '59f2284bd50a32fa2ce41d6d445bc9a8b6e48698d2086f2d966a89921df5a946',
    'choose.webp': '9a36acd322083aa648b0e43d896e1d14bd6ff8dd85e55811e32c18e59b91146a',
    'mac.avif': 'd7cc4855200e382557feca74a10ad976bbfbde46a14f35de5fc795d0c272d223',
    'mac.webp': '997b1ef803bc11bf15fb62c3725efe681536c46690cfcd4a953ebf9c60e77376',
    'narrow.avif': '9a8463aa516552dc65e24358ec59ee0f4542f7413cb0fcc5e33e55263beb6c81',
    'narrow-ready.avif': '200311b82d79255b77d1b2e8e3b6a62e3ef4e6bbed49c533255b8b7e5157e5ac',
    'og.png': 'a0430244970af6908d50b9135a0195f890d700f7c154cb1f56bde12edfb7b277'
}


# Tokens and deploy settings of whoever runs the tests must not change them.
CLEAN = {key: value for key, value in os.environ.items()
         if key not in ('GITHUB_TOKEN', 'GH_TOKEN', 'SITE_URL') and not key.startswith(('CF_PAGES_', 'CLOUDFLARE_'))}


def run(script, *args, **env):
    return subprocess.run([sys.executable, '-B', '-W', 'error', str(SITE / script), *map(str, args)],
                          capture_output=True, text=True, env=CLEAN | env)


def build(*args):
    return run('build.py', *args)


class Page(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.tags = []
        self.words = []
        self.feed(source)
        self.ids = [a['id'] for tag, a in self.tags if 'id' in a]
        self.links = [a['href'] for a in self.select('a')]
        self.text = re.sub(r'\s+', ' ', ' '.join(self.words))

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.words.append(data)

    def select(self, tag):
        return [a for name, a in self.tags if name == tag]


class Built(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.out = {}
        cls.page = {}
        for env in ('staging', 'production'):
            out = Path(temp.name) / env
            result = build(env, '--offline', '--latest', LATEST, '--out', out)
            if result.returncode or result.stderr:
                raise AssertionError(result.stdout + result.stderr)
            cls.out[env] = out
            cls.page[env] = Page((out / 'www/index.html').read_text())

    def test_reproducible(self):
        for env, out in self.out.items():
            with tempfile.TemporaryDirectory() as temp:
                result = build(env, '--offline', '--latest', LATEST, '--out', temp)
                self.assertEqual(result.returncode, 0, result.stderr)
                def snapshot(path):
                    return {p.relative_to(path): p.read_bytes() for p in path.rglob('*') if p.is_file()}
                self.assertEqual(snapshot(out), snapshot(Path(temp)))

    def test_assets_hashes_nginx_and_both_compression_formats(self):
        for env, out in self.out.items():
            files = {p.name: p for p in (out / 'www').iterdir()}
            conf = (out / 'nginx.conf').read_text()
            nginx_asset = re.search(r'location ~ "([^"]+)"', conf)[1]
            wanted = {'index.html', 'robots.txt'}
            if env == 'production':
                wanted.add('sitemap.xml')
            for name, path in files.items():
                if name.endswith(('.gz', '.br')):
                    self.assertIn(name[:-3], files)
                    continue
                if name not in ('index.html', 'robots.txt', 'sitemap.xml'):
                    self.assertRegex(name, '^' + ASSET + '$')
                    self.assertRegex('/' + name, nginx_asset)
                    self.assertEqual(name.split('.')[1], hashlib.sha256(path.read_bytes()).hexdigest()[:10])
                if path.suffix in ('.js', '.css', '.html', '.svg'):
                    wanted.update(re.findall(ASSET, path.read_text()))
                    wanted.update([name + '.gz', name + '.br'])
                    self.assertEqual(gzip.decompress(files[name + '.gz'].read_bytes()), path.read_bytes())
                    unpack = "process.stdout.write(require('zlib').brotliDecompressSync(require('fs').readFileSync(0)))"
                    self.assertEqual(subprocess.check_output(['node', '-e', unpack], input=files[name + '.br'].read_bytes()),
                                     path.read_bytes())
            self.assertEqual(wanted, set(files), env)

    def test_scripts_policy_and_server_headers(self):
        for env, out in self.out.items():
            page = self.page[env]
            rules = json.loads((out / 'headers.json').read_text())
            policy = rules['index.html']['Content-Security-Policy']
            sources = {d.split()[0]: d.split()[1:] for d in policy.split(';')}
            scripts = re.findall(r'<script>(.*?)</script>', page.source, re.S)
            self.assertTrue(scripts)
            self.assertEqual(len(scripts), sum('src' not in a and a.get('type') != 'application/ld+json'
                                               for a in page.select('script')))
            allowed = {"'sha256-" + base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() + "'" for s in scripts}
            self.assertEqual(set(sources['script-src']), {"'self'"} | allowed)
            styles = re.findall(r'<style>(.*?)</style>', page.source, re.S)
            self.assertEqual(len(styles), 1)
            style_allowed = {"'sha256-" + base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() + "'" for s in styles}
            self.assertEqual(set(sources['style-src']), {"'self'"} | style_allowed)
            for directive in ('default-src', 'form-action', 'base-uri', 'frame-ancestors'):
                self.assertEqual(sources[directive], ["'none'"])
            self.assertNotIn("unsafe-inline", policy)
            self.assertNotIn('connect-src', policy)
            self.assertEqual(sources['font-src'], ["'self'"])
            self.assertEqual(sources['img-src'], ["'self'", 'data:'])
            conf = (out / 'nginx.conf').read_text()
            for headers in rules.values():
                for key, value in headers.items():
                    self.assertIn(f'add_header {key} "{value}" always;', conf)
            self.assertIn('immutable', rules['hashed']['Cache-Control'])
            self.assertIn('gzip_static on;', conf)
            self.assertRegex(conf, r'location ~ \^/buy\(/\|\$\) \{\s+try_files /none @start;\s+\}\s+'
                                   r'location @start \{\s+return 302 /;')

    def test_no_external_assets_or_dead_local_links(self):
        for env, page in self.page.items():
            out = self.out[env] / 'www'
            self.assertEqual(len(page.ids), len(set(page.ids)))
            for tag, attrs in page.tags:
                for attr in attrs:
                    self.assertFalse(attr.startswith('on'), (tag, attr))
                for attr in ('href', 'src', 'srcset', 'poster'):
                    if attr not in attrs:
                        continue
                    value = attrs[attr]
                    if value.startswith('#'):
                        self.assertIn(value[1:], page.ids)
                    elif tag == 'a' and value.startswith('https://'):
                        continue
                    elif tag == 'link' and attrs['rel'] == 'canonical':
                        self.assertEqual((env, value), ('production', HOME))
                    elif tag == 'link' and attrs['rel'] == 'icon':
                        self.assertTrue(value.startswith('data:image/svg+xml,'))
                    else:
                        self.assertRegex(value, '^' + ASSET + '$')
                        self.assertTrue((out / value).is_file())
                for attr in ('for', 'aria-labelledby', 'aria-controls', 'aria-describedby'):
                    for target in attrs.get(attr, '').split():
                        self.assertIn(target, page.ids)
            css_texts = [sheet.read_text() for sheet in out.glob('*.css')] + re.findall(r'<style>(.*?)</style>', page.source, re.S)
            for text in css_texts:
                self.assertNotIn('@import', text)
                for url in re.findall(r'url\((.*?)\)', text):
                    self.assertTrue(url.startswith('#') or re.fullmatch(ASSET, url), url)
            for script in out.glob('*.js'):
                self.assertNotRegex(script.read_text(), r'https?://|\bfetch\(|XMLHttpRequest|sendBeacon|WebSocket')
                subprocess.run(['node', '--check', script], check=True)

    def test_no_other_engines_or_sales_copy(self):
        excluded = re.compile(rb'basalt|infernix|ninfer|vllm|sglang|tensorrt|exllama|mlc-llm|ollama|loopy|\bjade\b|phylotic|strata',
                              re.I)
        for root in [SITE / 'landing', SITE / 'shared', SITE / 'config', *(out / 'www' for out in self.out.values())]:
            for path in root.rglob('*'):
                if path.is_file():
                    self.assertIsNone(excluded.search(path.read_bytes()), path)
                    if path.suffix in ('.html', '.css', '.js', '.json'):
                        self.assertNotRegex(path.read_text(), r'(?i)\$42|\b(buy|paywall|subscription)\b|built-in chat|'
                                                              r'free hour|/v1/(order|offer)|buying minutes|'
                                                              r'\bai\s+connect|mcp|skill')

    def test_h9_download_budget_and_fallback_art(self):
        for env, page in self.page.items():
            out = self.out[env] / 'www'
            # Keep the original page budget and allow 1.5 KB gzip for the static matrix, explorer and rates.
            core = re.sub(r'<section class="band" id="hardware".*?</section>|<div class="rates">.*?</div>', '', page.source)
            self.assertLess(len(gzip.compress(core.encode(), 9)), 16500 if env == 'staging' else 16000)
            self.assertLess((out / 'index.html.gz').stat().st_size, 17500)
            self.assertLess((out / 'index.html.br').stat().st_size, 15000)
            self.assertNotIn('base64,', page.source)
            self.assertNotIn('{{', page.source)
            self.assertIn((SITE / 'shared/brand.svg').read_text().strip(), page.source)
            inline_css = ''.join(re.findall(r'<style>(.*?)</style>', page.source, re.S))
            css = inline_css + next(out.glob('style.*.css')).read_text()
            for name in ('stock', 'abliterated'):
                for ext in ('avif', 'webp'):
                    self.assertIn(next(out.glob(f'{name}.*.{ext}')).name, inline_css)
            self.assertEqual(len(list(out.glob('*.woff2'))), 2)
            for family in ('Hanken Grotesk', 'JetBrains Mono'):
                self.assertIn(family, css)
            for color in ('050711', 'f4f7ff', '6cfcff', 'a282ff', 'a3adc4', '2a3041', '0d101d', 'ffb84d'):
                self.assertIn('#' + color, css)

    def test_critical_css_anti_flashbang_and_asset_budgets(self):
        for env, page in self.page.items():
            out = self.out[env] / 'www'
            head = page.source.split('<head>', 1)[1].split('</head>', 1)[0]
            first_resource = min(head.index(tag) for tag in ('<style>', '<link', '<script'))
            for meta in ('<meta name="color-scheme" content="dark">', '<meta name="theme-color" content="#050711">'):
                self.assertIn(meta, head)
                self.assertLess(head.index(meta), first_resource)
            inline_css, = re.findall(r'<style>(.*?)</style>', page.source, re.S)
            self.assertIn('background:#050711', inline_css)
            self.assertIn('@font-face', inline_css)
            self.assertIn('#top{', inline_css)
            self.assertIn('.loader{', inline_css)
            links = [a for a in page.select('link') if a.get('rel') == 'stylesheet']
            self.assertEqual(len(links), 2)
            self.assertEqual(links[0].get('media'), 'print')
            self.assertEqual(links[0].get('id'), 'below-css')
            self.assertIn(f'<noscript><link rel="stylesheet" href="{links[0]["href"]}"></noscript>', head)
            style_hash = "'sha256-" + base64.b64encode(hashlib.sha256(inline_css.encode()).digest()).decode() + "'"
            self.assertIn(style_hash, (self.out[env] / 'nginx.conf').read_text())
            loader_match = re.search(r'<svg class="loader".*?</svg>', page.source, re.S)
            self.assertIsNotNone(loader_match)
            self.assertLess(len(gzip.compress(loader_match[0].encode(), 9, mtime=0)), 1500)
            for name in ('abliterated', 'stock'):
                self.assertLessEqual(next(out.glob(f'{name}.*.avif')).stat().st_size, 110_000)
                self.assertLessEqual(next(out.glob(f'{name}.*.webp')).stat().st_size, 120_000)
            for img in page.select('img'):
                self.assertEqual(img.get('loading'), 'lazy', img)
                self.assertEqual(img.get('decoding'), 'async', img)

    def test_landing_controls(self):
        for env, page in self.page.items():
            hero = Page(page.source.split('id="top"', 1)[1].split('</section>', 1)[0])
            toggle, = hero.select('input')
            self.assertEqual(toggle['type'], 'checkbox')
            self.assertEqual(toggle['role'], 'switch')
            self.assertEqual(toggle['id'], 'abliterate')
            self.assertNotIn('checked', toggle)
            self.assertEqual([label['for'] for label in hero.select('label')], ['abliterate'])
            self.assertIn('Abliterate', hero.text)
            self.assertNotIn('chooser', hero.source)
            self.assertNotIn('Replay', hero.text)
            for old in ('W′ =', 'Simulate stop', 'Restart demo', 'Pod deleted', 'Pause motion'):
                self.assertNotIn(old, page.source)
            out = self.out[env] / 'www'
            assets = page.source + ''.join(path.read_text() for ext in ('js', 'css') for path in out.glob(f'*.{ext}'))
            for old in ('motion', 'again', 'stock', 'clean', 'projected', 'original', 'stop-demo', 'stopped-info',
                        'offers-view', 'session-view', 'desktop', 'cli-only'):
                self.assertNotIn(old, page.ids)
                self.assertNotIn('#' + old, assets)
            self.assertNotIn('data-hours', assets)
            self.assertNotIn('.deleted', assets)
            self.assertCountEqual([a.get('name', a.get('id')) for a in page.select('input')],
                                  ['abliterate', 'model', 'model',
                                   'hours', 'compare', 'compare'] + ['gpu'] * 5 + ['rate'] * 8)
            self.assertEqual([a.get('class') for a in page.select('button')], ['copy'] * 5)
            self.assertTrue(all(a['aria-label'].startswith('Copy ') for a in page.select('button')))

    def test_exact_app_screenshots(self):
        for env, page in self.page.items():
            for name, digest in SCREENSHOTS.items():
                if env == 'staging' and name == 'og.png':
                    self.assertFalse(list((self.out[env] / 'www').glob('og.*.png')))
                    continue
                stem, suffix = name.split('.')
                path = next((self.out[env] / 'www').glob(f'{stem}.*.{suffix}'))
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
                self.assertEqual(path.read_bytes(), (SITE / 'landing' / name).read_bytes())
            frames = re.findall(r'<picture>(.*?)</picture>', page.source)[:2]
            for frame, stem, crop in zip(frames, ('choose', 'mac'), ('narrow', 'narrow-ready'), strict=True):
                picture = Page(frame)
                narrow, desktop = picture.select('source')
                self.assertEqual(narrow, {'media': '(max-width:619px)', 'width': '960', 'height': '786',
                                          'type': 'image/avif', 'srcset': f'{crop}.{SCREENSHOTS[crop + ".avif"][:10]}.avif'})
                self.assertEqual(desktop['srcset'], f'{stem}.{SCREENSHOTS[stem + ".avif"][:10]}.avif')
                img, = picture.select('img')
                self.assertEqual((img['width'], img['height']), ('1680', '1120'))
            alt = ' '.join(a['alt'] for a in page.select('img'))
            for text in ('RTX 3090', 'Qwen4-35B-A3B', '547 tok/s', 'Open in OpenCode', 'Stop GPU'):
                self.assertIn(text, alt)

    def test_app_search_and_social_metadata(self):
        for env, page in self.page.items():
            head = Page(page.source.split('</head>', 1)[0])
            title, = re.findall(r'<title>(.*?)</title>', head.source)
            title = Page(title).text
            self.assertTrue(title.startswith('Icepick — Free Desktop App & CLI'))
            self.assertLessEqual(len(title), 65)
            meta = {a.get('property', a.get('name')): a.get('content') for a in head.select('meta')}
            description = meta['description']
            self.assertTrue(description.startswith('Free desktop app & CLI'))
            self.assertTrue(145 <= len(description) <= 158)
            for fact in ('macOS', 'Windows', 'Linux', 'uncensored Muse & Qwen4', 'rented NVIDIA GPUs',
                         'from $0.18/hr', 'Encrypted SSH tunnel', 'No prompt logs'):
                self.assertIn(fact, description)
            canonical = [a['href'] for a in head.select('link') if a.get('rel') == 'canonical']
            social = {k: v for k, v in meta.items() if k and k.startswith(('og:', 'twitter:'))}
            graphs = re.findall(r'<script type="application/ld\+json">(.*?)</script>', head.source)
            if env == 'staging':
                self.assertEqual(meta['robots'], 'noindex')
                self.assertFalse(canonical or social or graphs)
                continue
            self.assertNotIn('robots', meta)
            self.assertEqual(canonical, [HOME])
            image = HOME + 'og.' + SCREENSHOTS['og.png'][:10] + '.png'
            common = {'title': title, 'description': description, 'image': image, 'image:alt': social['og:image:alt']}
            self.assertIn('Icepick', common['image:alt'])
            expected = {'og:type': 'website', 'og:site_name': 'Icepick', 'og:url': HOME, 'og:image:width': '1200',
                        'og:image:height': '630', 'twitter:card': 'summary_large_image'}
            expected.update({f'{p}:{k}': v for p in ('og', 'twitter') for k, v in common.items()})
            self.assertEqual(social, expected)
            graph, = map(json.loads, graphs)
            self.assertEqual(graph['@context'], 'https://schema.org')
            app, faq = graph['@graph']
            version = json.loads(json.loads(LATEST.read_text())['list'])['version']
            self.assertEqual(app, {'@type': 'SoftwareApplication', 'name': 'Icepick',
                                   'applicationCategory': 'DeveloperApplication',
                                   'operatingSystem': ['macOS', 'Windows', 'Linux'], 'softwareVersion': version,
                                   'url': HOME, 'downloadUrl': HOME + '#download', 'image': image, 'description': description,
                                   'offers': {'@type': 'Offer', 'price': '0', 'priceCurrency': 'USD'}})
            section = page.source.split('id="questions"', 1)[1].split('</section>', 1)[0]
            rows = re.findall(r'<details[^>]*><summary>(.*?)</summary><p>(.*?)</p></details>', section)
            self.assertEqual(len(rows), 5)
            self.assertEqual(len(rows), len(Page(section).select('details')))
            self.assertEqual(rows[4], (
                'When does billing stop?',
                'When the GPU is released. Press Stop GPU, run icepick down, or let idle auto-stop and the hard stop limit '
                'end it. Auto-stop needs your computer awake, so check your provider dashboard if the connection drops.'
            ))
            self.assertEqual(faq, {'@type': 'FAQPage', 'mainEntity': [
                {'@type': 'Question', 'name': Page(question).text,
                 'acceptedAnswer': {'@type': 'Answer', 'text': Page(answer).text}}
                for question, answer in rows
            ]})

    def test_crawler_files(self):
        for env, out in self.out.items():
            www = out / 'www'
            rules = json.loads((out / 'headers.json').read_text())
            conf = (out / 'nginx.conf').read_text()
            self.assertIn('image/png png;', conf)
            expected = {'robots.txt': 'text/plain'}
            if env == 'production':
                robots = f'User-agent: *\nAllow: /\nSitemap: {HOME}sitemap.xml\n'
                expected['sitemap.xml'] = 'application/xml'
                root = ET.parse(www / 'sitemap.xml').getroot()
                ns = '{http://www.sitemaps.org/schemas/sitemap/0.9}'
                self.assertEqual(root.tag, ns + 'urlset')
                self.assertEqual([u.findtext(ns + 'loc') for u in root], [HOME])
            else:
                robots = 'User-agent: *\nDisallow: /\n'
                self.assertFalse((www / 'sitemap.xml').exists())
                self.assertNotIn('sitemap.xml', conf)
                self.assertNotIn('sitemap.xml', rules)
            self.assertEqual((www / 'robots.txt').read_text(), robots)
            for name, mime in expected.items():
                block = conf.split('location = /' + name + ' {', 1)[1].split('\n}', 1)[0]
                self.assertIn(f'default_type {mime};', block)
                self.assertEqual(rules[name], {'Cache-Control': 'public, max-age=3600', 'X-Content-Type-Options': 'nosniff'})
                for key, value in rules[name].items():
                    self.assertIn(f'add_header {key} "{value}" always;', block)

    def test_page_font_coverage(self):
        fonts = json.loads((SITE / 'fonts/cut/fonts.json').read_text())
        sample = json.loads((SITE / 'landing/answer.json').read_text())['content']
        for env, page in self.page.items():
            body = Page(page.source.split('<body>', 1)[1])
            css = next((self.out[env] / 'www').glob('style.*.css')).read_text()
            generated = ''.join(re.findall(r'content:"([^"]*)"', css))
            labels = ''.join(attrs.get(key, '') for _, attrs in body.tags for key in ('alt', 'aria-label', 'title'))
            copy = body.text + generated + labels + ' '.join(sample.split())
            for key in ('say', 'type'):
                missing = set(copy) - set(fonts[key]['characters'])
                self.assertFalse(missing, (env, key, missing))

    def test_speedups_use_the_correct_direction(self):
        data = json.loads((SITE / 'landing/muse.json').read_text())
        for name in ('muse', 'qwen'):
            for task, measurement in data[name].items():
                if isinstance(measurement, list):
                    app, baseline, gain = measurement
                    ratio = baseline / app if task in ('prompt', 'session') else app / baseline
                    # Rates and factors are rounded independently in the original report.
                    self.assertAlmostEqual(gain, ratio, delta=0.11, msg=(name, task))

    def test_muse_and_qwen(self):
        for page in self.page.values():
            for group in ('model', 'compare'):
                choices = [a for a in page.select('input') if a.get('name') == group]
                self.assertEqual([(a['value'], 'checked' in a) for a in choices], [('muse', True), ('qwen', False)])
            self.assertEqual(page.text.count('Default llama.cpp'), 3)
            for fact in ('Muse Glimmer 1.5 30B Unbound', 'Qwen4 35B-A3B Heretic v3', '5.7×', '2.8×', '0/64', '2/208',
                         '12,100', '21,700', '13/14', '1,852', '2,073', '12-step session', 'follow-up', '64 ms', '30 ms',
                         '900-token', 'Blackwell', 'sm_120', 'NVFP4T', '2,529', '890', 'DFlash-2', '115.9 MiB',
                         '0376b39f9', 'December 26, 2026'):
                self.assertIn(fact, page.text)
            for kind, app, base in [('m',510,90), ('q',546,192)]:
                for rate in (app,base):
                    self.assertEqual(page.source.count(f'<b class="{kind}">{rate}</b>'), 2)
                self.assertIn(f'<span class="{kind}">{app}</span>', page.source)
                self.assertIn(f'{app/base:.1f}×', page.text)

    def test_benchmark_overview(self):
        for page in self.page.values():
            overview = Page(page.source.split('id="benchmarks"', 1)[1].split('</section>', 1)[0])
            metrics = overview.source.split('<dl class="metrics">', 1)[1].split('</dl>', 1)[0]
            self.assertEqual(re.findall(r'<dt>(.*?)</dt>', metrics),
                             ['25K prompt read', 'Refusals', 'First token on follow-up'])
            self.assertNotIn('13/14', overview.text)
            for fact in ('Icepick', 'Default llama.cpp', 'Python generation'):
                self.assertIn(fact, overview.text)
            speed, engine = re.findall(r'<details[^>]*>(.*?)</details>', overview.source)
            self.assertFalse(any('open' in el for el in overview.select('details')))
            self.assertIn('id="race"', speed)
            self.assertIn('All 7 workloads and Python simulation', Page(speed).text)
            self.assertIn('<h3>900-token Python simulation at measured speeds</h3>', speed)
            self.assertIn('Speedups use unrounded rates', speed)
            self.assertIn('two alternating rounds on identical weights', speed)
            self.assertEqual(speed.count('class="fine"'), 1)
            self.assertEqual(len(Page(speed).select('tr')), 8)
            self.assertNotRegex(engine, 'SHA-256|Hugging Face')
            for fact in ('How Icepick runs faster', 'Parallel weight downloads', '256 MiB chunks', '16 to 32 parallel streams',
                         '2,529 to 890 per step', 'DFlash-2',
                         'An RTX 5090 on 10 Gbit/s downloaded 37.1 GB of Qwen4 files in 43 seconds.'):
                self.assertIn(fact, Page(engine).text)

    def test_sections(self):
        for env, page in self.page.items():
            sections = 'top app download agents vision benchmarks speed hardware privacy providers price calc questions sent'
            order = [page.ids.index(section) for section in sections.split()]
            self.assertEqual(order, sorted(order))
            nav = Page(page.source.split('<nav', 1)[1].split('<details', 1)[0])
            self.assertEqual(nav.links, ['#app', '#download', '#benchmarks', '#privacy', '#providers'])
            self.assertIn('App Download Speed Privacy Pricing', nav.text)
            footer = Page(page.source.split('<footer>', 1)[1])
            self.assertEqual(footer.links, ['#top', '#app', '#download', '#privacy'])
            hero = page.source.split('id="top"', 1)[1].split('</section>', 1)[0]
            self.assertNotIn('class="shell"', hero)
            self.assertNotIn('install-mac.sh', hero)
            self.assertNotIn('source', page.ids)
            self.assertNotRegex(page.source, r'github\.com/1905/icepick(?!/releases/)|git clone|0\.5\.[23]|Same engine|10 GPUs')
            self.assertIn('v0.5.0' if env == 'production' else 'Icepick Dev', page.text)

    def test_desktop_or_cli_then_opencode(self):
        for page in self.page.values():
            setup = Page(page.source.split('id="agents"', 1)[1].split('id="vision"', 1)[0])
            for fact in ('Start GPU', 'Open in OpenCode', 'icepick opencode setup', '/models', 'Ctrl+T', 'reasoning effort',
                         'Muse #low #medium #high #xhigh', 'Qwen4 #off #low #high #xhigh', 'Local OpenAI-compatible API',
                         'Use this URL and your Icepick API key. Claude Code needs an adapter.', 'http://127.0.0.1:8933/v1'):
                self.assertIn(fact, setup.text)
            self.assertNotIn('Cursor', setup.text)
            self.assertEqual(page.text.count('#xhigh'), 2)

    def test_provider_accounts_and_rates(self):
        referral = 'https://lium.io/register?ref=LIUM-0ACHKZFB'
        for page in self.page.values():
            providers = Page(page.source.split('id="providers"', 1)[1].split('</section>', 1)[0])
            clouds = [referral, 'https://cloud.vast.ai/', 'https://www.runpod.io/']
            self.assertEqual(providers.links, clouds + ['#hardware'])
            self.assertEqual(page.links.count('#price'), 1)
            self.assertIn('<div id="price"><h3>GPU bill</h3><div id="calc">', providers.source)
            self.assertLess(providers.source.index('class="account"'), providers.source.index('id="price"'))
            self.assertEqual(page.links.count(referral), 1)
            self.assertIn('Connect your own cloud API key and pay the provider directly.', providers.text)
            self.assertEqual(re.findall(r'<th scope="col">(.*?)</th>', providers.source),
                             ['Cloud account', 'Payment methods', 'Notes'])
            body = providers.source.split('<tbody>', 1)[1].split('</tbody>', 1)[0]
            rows = [Page(row) for row in re.findall(r'<tr>(.*?)</tr>', body)]
            self.assertNotIn('$', body)
            self.assertEqual(body.count('class="kyc"'), 1)
            self.assertEqual(rows[0].select('a')[0]['rel'].split(), ['sponsored', 'noopener'])
            expected = [
                'Lium USDT, TAO or card Card adds 3%. Referral link.',
                'Vast Crypto or card Check host download fees.',
                'RunPod Crypto or card KYC for crypto'
            ]
            for row, text, link in zip(rows, expected, clouds, strict=True):
                self.assertEqual(row.text.strip(), text)
                self.assertEqual(row.links, [link])
                self.assertEqual(len(row.select('td')), 2)
            rates = providers.source.split('<div class="rates">', 1)[1].split('</div>', 1)[0]
            self.assertEqual([Page(row).text for row in re.findall(r'<label>(.*?)</label>', rates)], [
                'RTX 3090 Lium $0.18', 'RTX PRO 4000 Lium $0.23', 'RTX 4090 Lium $0.32', 'RTX PRO 4500 RunPod $0.34',
                'RTX 5090 Lium $0.40', 'RTX 5090 Vast $0.45', 'RTX 5090 RunPod Community $0.69',
                'RTX 5090 RunPod Data Center $1.39'
            ])

    def test_hardware_config(self):
        data = json.loads((SITE / 'config/hardware.json').read_text())
        cards = {gpu['name']: gpu for gpu in data['gpus']}
        self.assertEqual(len(data['gpus']), 5)
        expected = {
            'RTX 5090': (510, .40, .22, 600, .40, .19),
            'RTX 3090': (260, .18, .19, 264, .18, .19),
            'RTX PRO 4000': (171, .23, .37, 314, .23, .20),
            'RTX PRO 4500': (275, .34, .34, 444, .34, .21),
            'RTX 4090': (313, .32, .28, 324, .32, .27)
        }
        self.assertEqual(cards.keys(), expected.keys())
        self.assertNotIn('range', cards['RTX 5090']['qwen'])
        self.assertEqual(cards['RTX 5090']['qwen']['paired'], 546)
        for name, card in cards.items():
            self.assertTrue(set(card['vram']) <= {24, 32})
            small = card['vram'] == [24]
            self.assertEqual(card['muse']['format'], 'NVFP4T' if card['sm'] == 'sm_120' else 'INT4-Q4_K')
            self.assertEqual(card['qwen']['format'], 'UD-Q3_K_XL' if small else 'UD-Q4_K_XL')
            self.assertEqual(card['muse']['context'], '131K' if small else '262K')
            self.assertEqual(card['qwen']['context'], '65K' if small else '131K')
            for i, model in enumerate(('muse', 'qwen')):
                fit = card[model]
                speed, hourly, cost = expected[name][3*i:3*i+3]
                self.assertEqual((fit['tps'], fit['hourly'], fit['per_million']), (speed, hourly, cost))
                self.assertEqual(round(hourly * 1e6 / (speed * 3600), 2), cost)

    def test_hardware_matrix_and_explorer(self):
        gpus = json.loads((SITE / 'config/hardware.json').read_text())['gpus']
        for page in self.page.values():
            hero = Page(page.source.split('id="top"', 1)[1].split('</section>', 1)[0])
            self.assertIn('Free desktop app and CLI for macOS, Windows and Linux.', hero.text)
            self.assertIn('Run uncensored Muse and Qwen4 on rented NVIDIA GPUs from $0.18/hr', hero.text)
            self.assertIn('encrypted SSH tunnel. No prompt logs.', hero.text)
            self.assertNotRegex(page.text, r'\b20\s*GB\b|RTX A4500|RTX 4000 Ada|\bR2\b')
            hardware = Page(page.source.split('id="hardware"', 1)[1].split('</section>', 1)[0])
            self.assertIn('Compare GPUs', hardware.text)
            self.assertIn('Full specs for all 5 GPUs', hardware.text)
            self.assertIn('class="matrix"', hardware.source.split('<details>', 1)[1].split('</details>', 1)[0])
            self.assertEqual(hardware.source.count('<small hidden>Lowest $/1M</small>'), len(gpus))
            self.assertIn('Per 1M output tokens (code)', hardware.text)
            self.assertEqual(hardware.text.count('Observed $/hr'), 2)
            self.assertNotIn('image', hardware.ids)
            self.assertNotIn('Prose', hardware.text)
            self.assertIn('600 tok/s sustained code (546 tok/s on the paired Python test)', hardware.text)
            estimate = hardware.source.split('class="estimate">', 1)[1].split('</p>', 1)[0]
            self.assertEqual(Page(estimate).text, 'Muse speeds are Python on the RTX 5090 and mixed code on the other cards. '
                             'Qwen4 speeds are sustained code on all five.')
            self.assertIn('#price', hardware.links)
            choices = [a for a in hardware.select('input') if a['name'] == 'gpu']
            self.assertEqual([a['value'] for a in choices], ['0', '1', '2', '3', '4'])
            rows = re.findall(r'<tr><th scope="row">(.*?)</tr>', hardware.source)
            self.assertEqual(len(rows), 5)
            groups = re.findall(r'<tbody>(.*?)</tbody>', hardware.source)
            self.assertEqual(len(groups), 2)
            self.assertIn('Blackwell sm_120 Image A · 115.9 MiB', Page(groups[0]).text)
            self.assertIn('Ampere & Ada sm_86 / sm_89 Image B · 147.6 MiB', Page(groups[1]).text)
            for gpu in gpus:
                name = gpu['name'] + '<small>'
                self.assertIn(name, groups[0 if gpu['sm'] == 'sm_120' else 1])
                row, = [Page(s) for s in rows if s.startswith(name)]
                self.assertIn(' / '.join(map(str, gpu['vram'])) + ' GB', row.text)
                for model in ['muse', 'qwen']:
                    fit = gpu[model]
                    self.assertIn(f'{fit["format"]} {fit["context"]}', row.text)
                    self.assertIn(f'{fit["tps"]} tok/s ${fit["per_million"]:.2f}/1M', row.text)

    def test_gpu_bill(self):
        for page in self.page.values():
            calc = Page(page.source.split('id="calc"', 1)[1].split('</section>', 1)[0])
            radios = [a for a in calc.select('input') if a.get('name') == 'rate']
            self.assertIn('GPU and starting rate', calc.text)
            self.assertEqual([a['value'] for a in radios], ['0.18', '0.23', '0.32', '0.34', '0.40', '0.45', '0.69', '1.39'])
            self.assertEqual([a['data-gpu'] for a in radios], ['1', '2', '4', '3', '0', '0', '0', '0'])
            self.assertEqual([a['value'] for a in radios if 'checked' in a], ['0.40'])
            self.assertEqual([f"{float(a['value']) * 4 * 30:.2f}" for a in radios],
                             ['21.60', '27.60', '38.40', '40.80', '48.00', '54.00', '82.80', '166.80'])
            self.assertIn('$48.00 / month', calc.text)
            self.assertIn('Per million output tokens, writing code', calc.text)
            self.assertIn('Based on a 30-day month, before provider fees.', calc.text)
            self.assertIn('Token costs assume nonstop code output; prose costs more.', calc.text)
            self.assertIn('Muse 510 tok/s $0.22 Qwen4 600 tok/s $0.19', calc.text)

    def test_native_images_and_opencode(self):
        for page in self.page.values():
            vision = Page(page.source.split('id="vision"', 1)[1].split('</section>', 1)[0])
            self.assertEqual(page.text.count('13/14'), 2)
            for fact in ('Native image input', 'Muse 13/14', 'Qwen4 13/14', 'OpenCode', 'image file', 'locally', 'follow-ups',
                         '14 test screenshots: code errors, layouts, tables and charts, including 4K.'):
                self.assertIn(fact, vision.text)

    def test_privacy_route(self):
        for env, page in self.page.items():
            route = Page(page.source.split('id="privacy"', 1)[1].split('</section>', 1)[0])
            self.assertNotIn('shield', route.source)
            self.assertFalse(route.select('input') or route.select('button'))
            self.assertEqual(re.findall(r'<dt>(.*?)</dt>', route.source), ['Your machine', 'SSH tunnel', 'Rented GPU'])
            machine, tunnel, rented = re.findall(r'<dd>(.*?)</dd>', route.source)
            for fact in ('Ed25519', 'The private key stays on your computer. No telemetry.',
                         '<a href="#sent">Does Icepick phone home?</a>'):
                self.assertIn(fact, machine)
            self.assertEqual(tunnel, 'Prompts go straight to your GPU and replies come straight back. '
                             'Follow-ups send only what changed. An optional SOCKS5 VPN exits through the GPU.')
            for fact in ('No prompt or reply logs', 'host could still read RAM', 'deletes the pod and weights'):
                self.assertIn(fact, rented)
            self.assertEqual(route.text.count('RAM'), 1)
            for fact in ('Verified weights', 'Hugging Face SHA-256',
                         'Icepick pins each Hugging Face commit and checks every file before loading.'):
                self.assertIn(fact, route.text)
            commits = route.source.split('<div class="commits">', 1)[1].split('</div>', 1)[0]
            weights = {href: Page(body).text for href, body in re.findall(r'<a href="([^"]+)">(.*?)</a>', commits)}
            for repo, revision, label in (
                ('the1905/Muse-Glimmer-1.5-30B-Unbound-NVFP4-GGUF',
                 '2d3cfc0ae4df23787f2441e420ae52ee617049cb', 'Blackwell NVFP4'),
                ('nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF',
                 '219744f11c812a6c6db5e3afa82ae05d25859f98', 'Ampere & Ada INT4'),
                ('OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF',
                 'a31d2884817f3a887bf3df014d9ac4106a287b18', 'Qwen4'),
            ):
                url = f'https://huggingface.co/{repo}/tree/{revision}'
                self.assertIn(url, weights)
                self.assertIn(label, weights[url])
                self.assertIn(revision[:8], weights[url])
            for duplicate in ('No prompts, keys or replies', 'Signed updates', 'GitHub Releases', '115.9 MiB'):
                self.assertNotIn(duplicate, route.text)
            questions = page.source.split('id="questions"', 1)[1].split('</section>', 1)[0]
            sent = Page(questions.split('<details id="sent">', 1)[1].split('</details>', 1)[0])
            self.assertEqual(sent.text.strip(), 'Does Icepick phone home? Only to check GitHub Releases for app updates. '
                             'The rented GPU pulls the engine and weights straight from Hugging Face.')
            image, = route.select('img')
            self.assertRegex(image['src'], r'^route\.[a-f0-9]{10}\.svg$')
            self.assertEqual(image['loading'], 'lazy')
            self.assertIn('image/svg+xml svg;', (self.out[env] / 'nginx.conf').read_text())
            svg = ET.parse(self.out[env] / 'www' / image['src'])
            refs = {'#' + node.get('id') for node in svg.iter() if 'id' in node.attrib}
            for node in svg.iter():
                self.assertNotIn(node.tag.split('}')[-1], ('script', 'style', 'foreignObject', 'image'))
                for name, value in node.attrib.items():
                    self.assertFalse(name.startswith('on'))
                    if name.endswith('href'):
                        self.assertIn(value, refs)
                    for url in re.findall(r'url\(([^)]+)\)', value):
                        self.assertIn(url, refs)

    def test_desktop_and_cli(self):
        for page in self.page.values():
            section = Page(page.source.split('id="app"', 1)[1].split('id="download"', 1)[0])
            self.assertNotIn('editions', section.source)
            self.assertNotIn('icepick serve', section.text)
            self.assertEqual(re.findall(r'<h3>(.*?)</h3>', section.source), ['Choose a GPU', 'Manage a live session'])
            self.assertFalse(section.select('p'))
            self.assertEqual(re.findall(r'<div>[^<]*<code>(.*?)</code></div>', section.source),
                             ['icepick connect lium', 'icepick offers', 'icepick up --effort high',
                              'icepick status', 'icepick log', 'icepick down'])
            self.assertEqual(len(section.select('figure')), 2)
            self.assertFalse(section.select('input'))
            self.assertNotIn('role="radiogroup"', section.source)
            self.assertFalse(any('hidden' in attrs for tag, attrs in section.tags))

    def test_no_loopback_or_private_host_in_built_site(self):
        for env, out in self.out.items():
            for path in (out / 'www').rglob('*'):
                self.assertNotIn(b'http://localhost:', path.read_bytes().lower(), (env, path.name))
                self.assertNotIn(b'.invalid', path.read_bytes().lower(), (env, path.name))

    def test_one_setting_names_the_release_repository(self):
        for env in FILES:
            source = (SITE / 'config' / f'{env}.json').read_text()
            self.assertEqual(source.count(REPO), 1)
            self.assertEqual(json.loads(source)['release_repo'], REPO)

    def test_configured_install_and_dock(self):
        def commands(markup):
            return [''.join(Page(code).words) for code in re.findall(r'<code>(.*?)</code><button', markup)]

        for env, page in self.page.items():
            config = json.loads((SITE / 'config' / f'{env}.json').read_text())
            root = FILES[env]
            for key, target, count in [('install', 'mac', 1), ('cli_install', 'cli', 1)]:
                config[key] = config[key].replace('{release_repo}', config['release_repo'])
                self.assertEqual(config[key], f'curl -fsSL {INSTALLERS[env]}install-{target}.sh | bash')
                self.assertEqual(page.source.replace('<wbr>', '').count(config[key]), count)
            app = 'icepick-dev' if env == 'staging' else 'icepick'
            brew = f'1905/tap/{app}'
            windows = next(name for name in PACKAGES[env]['standalone'] if name.endswith('.zip'))
            powershell = rf'irm {root}{windows} -OutFile {app}.zip; Expand-Archive {app}.zip -DestinationPath .\{app}'
            downloads = page.source.split('id="download"', 1)[1].split('</section>', 1)[0]
            groups = re.split(r'<div class="(?:platforms bundle|install[^"]*)"', downloads)
            desktop, mac, cli = map(Page, groups[1:])
            self.assertIn('Desktop + CLI', desktop.text)
            self.assertIn('macOS desktop', mac.text)
            self.assertIn('CLI only', cli.text)
            self.assertEqual(re.findall(r'<p>(.*?)</p>', desktop.source), ['Run <code>bin/icepick-app</code>.'])
            self.assertIn('<p class="fine">On a headless server, run <code>icepick serve</code>.</p>', cli.source)
            self.assertEqual(desktop.links, [root + name for name in PACKAGES[env]['bundle']])
            self.assertFalse(cli.links or mac.links)
            self.assertEqual(commands(cli.source), [f'brew install {brew}', powershell, config['cli_install']])
            self.assertEqual(commands(mac.source), [f'brew install --cask {brew}', config['install']])
            self.assertEqual([b['aria-label'] for b in cli.select('button')],
                             ['Copy macOS CLI command', 'Copy Windows CLI command', 'Copy Linux CLI command'])
            for dock in (desktop, cli):
                platforms = [a['data-os'] for tag, a in dock.tags if 'data-os' in a]
                self.assertEqual(platforms, ['mac', 'windows', 'linux'])
            for key in platforms:
                self.assertIn((SITE / 'shared' / f'{key}.svg').read_text().strip(), desktop.source)
            self.assertEqual([a['data-cpu'] for a in desktop.select('a')], ['arm64', 'x86_64', 'x86_64', 'x86_64'])
            self.assertEqual(downloads.count('role="status"'), 5)
            self.assertEqual({a for a in page.links if a.startswith('https://github.com/')}, set(desktop.links))
            self.assertEqual([a['href'] for a in page.select('a') if 'data-get' in a], ['#download'] * 2)
            self.assertEqual('Test version' in page.text, env == 'staging')
            self.assertEqual('Homebrew (dev)' in page.text, env == 'staging')
            self.assertEqual('noindex' in page.source, env == 'staging')
            if env == 'production':
                for file in (self.out[env] / 'www').iterdir():
                    self.assertNotIn(b'/dev/', file.read_bytes(), file)
                    self.assertNotIn(b'Icepick-Dev', file.read_bytes(), file)
                    self.assertNotIn(b'icepick-dev', file.read_bytes(), file)


class Refused(unittest.TestCase):
    def stops(self, why, *args):
        with tempfile.TemporaryDirectory() as temp:
            result = build(*args, '--out', temp)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(why, result.stderr)
            self.assertFalse((Path(temp) / 'www').exists())

    def test_invalid_version(self):
        for version in ('0.5.0-rc.1', '../x'):
            with tempfile.NamedTemporaryFile('w', suffix='.json') as manifest:
                json.dump({'list': json.dumps({'version': version})}, manifest)
                manifest.flush()
                self.stops('is not a full release', 'production', '--offline', '--latest', manifest.name)
            self.stops('is not a full release', 'production', '--offline', '--version', version)

    def test_invalid_site_url(self):
        for url in ('http://icepick.example', 'https://icepick.example/"><script>', '/'):
            self.stops('is not a public https address', 'production', '--offline', '--version', '1.2.3', '--site-url', url)

    def test_offline_never_uses_network(self):
        self.stops('needs --latest', 'production', '--offline')
        self.stops('needs --latest', 'production', '--offline', '--latest', 'https://example.invalid/latest.json')



class Releases(unittest.TestCase):
    """Finding a release and checking its files, with a fake network."""
    def settings(self, env='production', answers=(), tokens=(), **args):
        """Return the settings and all requests. Every address outside of answers fails, except HEAD."""
        answers, requests = dict(answers), []

        def urlopen(request, timeout):
            requests.append(request)
            url = request.full_url
            if request.get_method() == 'HEAD':
                return io.BytesIO()
            if url not in answers:
                raise urllib.error.HTTPError(url, 404, 'Not Found', {}, None)
            return io.BytesIO(json.dumps(answers[url]).encode())

        args = {'environment': env, 'offline': False, 'latest': None, 'version': None, 'site_url': None, **args}
        with patch('urllib.request.urlopen', urlopen), patch.dict(os.environ, CLEAN | dict(tokens), clear=True):
            config = run_path(str(SITE / 'build.py'))['settings'](Namespace(**args))
        return config, requests

    def release(self, tag, env='production', without=None):
        names = [name.replace('0.5.0', tag.removeprefix('v')) for kind in PACKAGES[env].values() for name in kind]
        names += ['install-mac.sh', 'install-cli.sh', 'SHA256SUMS']
        return {'tag_name': tag, 'assets': [{'name': name} for name in names if name != without]}

    def links(self, config):
        return [file['link'] for key in ('downloads', 'cli_downloads') for system in config[key] for file in system['files']]

    def heads(self, env):
        packages = PACKAGES[env]['bundle'] + PACKAGES[env]['standalone']
        return [('HEAD', FILES[env] + name) for name in packages] + [
            ('HEAD', INSTALLERS[env] + name) for name in ('install-mac.sh', 'install-cli.sh')]

    def asked(self, requests):
        return [(request.get_method(), request.full_url) for request in requests]

    def test_public_repository_without_a_token(self):
        manifest = json.loads(LATEST.read_text())
        newest = RELEASES + 'latest/download/latest.json'
        for env, args, first in [('production', {}, [('GET', newest)]), ('production', {'latest': str(LATEST)}, []),
                                 ('production', {'version': '0.5.0'}, []), ('staging', {}, [])]:
            config, requests = self.settings(env, {newest: manifest}, **args)
            self.assertCountEqual(self.asked(requests), first + self.heads(env))
            self.assertFalse(any(request.has_header('Authorization') for request in requests))
            self.assertEqual(config['version'], 'v0.5.0' if env == 'production' else 'Icepick Dev')

    def test_private_repository_with_a_token(self):
        for name in ('GITHUB_TOKEN', 'GH_TOKEN'):
            for env, tag, path, args in [('production', 'v0.6.1', 'latest', {}),
                                         ('production', 'v0.6.1', 'tags/v0.6.1', {'version': '0.6.1'}),
                                         ('production', 'v0.5.0', 'tags/v0.5.0', {'latest': str(LATEST)}),
                                         ('staging', 'icepick-dev', 'tags/icepick-dev', {})]:
                config, requests = self.settings(env, {API + path: self.release(tag, env)}, {name: 'secret'}, **args)
                self.assertEqual(self.asked(requests), [('GET', API + path)])
                self.assertEqual(requests[0].get_header('Authorization'), 'Bearer secret')
                self.assertEqual(requests[0].get_header('Accept'), 'application/vnd.github+json')
                self.assertEqual(len(self.links(config)), 8)
                for link in self.links(config):
                    self.assertTrue(link.startswith(f'{RELEASES}download/{tag}/'), link)
                if env == 'production':
                    self.assertEqual(config['version'], tag)
                    self.assertTrue(all(tag.removeprefix('v') in link.rsplit('/', 1)[1] for link in self.links(config)))

    def test_missing_release_files_stop_the_build(self):
        full = self.release('v0.6.1')
        expected = [file['name'] for file in full['assets'] if file['name'] != 'SHA256SUMS']
        self.assertEqual(len(expected), 10)
        for name in expected:
            for path, args in [('latest', {}), ('tags/v0.6.1', {'version': '0.6.1'})]:
                with self.assertRaisesRegex(SystemExit, 'v0.6.1 of 1905/icepick lacks ' + re.escape(name)):
                    answers = {API + path: self.release('v0.6.1', without=name)}
                    self.settings('production', answers, {'GH_TOKEN': 'secret'}, **args)

    def test_unusable_releases_stop_the_build(self):
        for tag, why in [('v0.6.1-rc.1', 'is not a full release'), ('0.6.1', "'0.6.1' of 1905/icepick is not v0.6.1")]:
            with self.assertRaisesRegex(SystemExit, why):
                self.settings('production', {API + 'latest': self.release(tag)}, {'GH_TOKEN': 'secret'})
        with self.assertRaises(SystemExit) as stopped:
            self.settings('production', {}, {'GH_TOKEN': 'secret'}, version='0.6.1')
        self.assertEqual(str(stopped.exception), 'FAILED: GitHub release v0.6.1 of 1905/icepick: HTTP Error 404: Not Found')

    def test_offline_asks_nobody(self):
        for args in ({'latest': str(LATEST)}, {'version': '0.5.0'}):
            for env in FILES:
                self.assertEqual(self.settings(env, tokens={'GH_TOKEN': 'secret'}, offline=True, **args)[1], [])

    def test_version_and_site_url_options(self):
        with tempfile.TemporaryDirectory() as temp:
            result = build('production', '--offline', '--version', '1.2.3', '--latest', LATEST,
                           '--site-url', 'https://icepick.example', '--out', temp)
            self.assertEqual(result.returncode, 0, result.stderr)
            www = Path(temp) / 'www'
            page = Page((www / 'index.html').read_text())
            self.assertIn('v1.2.3', page.text)
            self.assertIn(RELEASES + 'download/v1.2.3/Icepick-1.2.3-mac-arm64.dmg', page.links)
            self.assertNotIn('0.5.0/', page.source)
            self.assertNotIn('pages.dev', page.source)
            self.assertIn('<link rel="canonical" href="https://icepick.example/">', page.source)
            self.assertIn('"downloadUrl":"https://icepick.example/#download"', page.source)
            self.assertIn('\nSitemap: https://icepick.example/sitemap.xml\n', (www / 'robots.txt').read_text())
            self.assertIn('<loc>https://icepick.example/</loc>', (www / 'sitemap.xml').read_text())


class Pages(unittest.TestCase):
    """The Cloudflare Pages directory and the commands that publish it."""
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)

    def stage(self, *args, **env):
        out = self.temp / 'pages'
        result = run('deploy_pages.py', '--offline', '--latest', LATEST, '--stage-only', out, *args, **env)
        self.assertEqual((result.returncode, result.stderr), (0, ''), result.stdout)
        # Pages ignores rules beyond the 100th and lines beyond 2,000 characters.
        lines = (out / '_headers').read_text().splitlines()
        self.assertLess(max(map(len, lines)), 2000)
        self.assertLessEqual(sum(line.startswith('/') for line in lines), 100)
        rules = {}
        for block in (out / '_headers').read_text().split('\n\n'):
            path, *lines = block.strip().split('\n')
            self.assertNotIn(path, rules)
            rules[path] = dict(line.strip().split(': ', 1) for line in lines)
        for path in out.rglob('*'):
            self.assertNotIn(path.suffix, ('.gz', '.br'))
            if path.is_file():
                self.assertNotIn(b'http://localhost:', path.read_bytes().lower(), path)
        return out, rules

    def policy(self, folder, root, rules):
        """The page and its policy belong together, and each hashed file has its own cache rule."""
        page = Page((folder / 'index.html').read_text())
        self.assertEqual(rules[root], rules[root + 'index.html'])
        self.assertEqual(rules[root]['Cache-Control'], 'no-cache')
        sources = {part.split()[0]: part.split()[1:] for part in rules[root]['Content-Security-Policy'].split(';')}
        self.assertEqual(sources['default-src'], ["'none'"])
        for tag in ('script', 'style'):
            inline = re.findall(f'<{tag}>(.*?)</{tag}>', page.source, re.S)
            hashes = ["'sha256-" + base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() + "'" for s in inline]
            self.assertEqual(sources[tag + '-src'], ["'self'", *hashes])
        assets = {path.name for path in folder.iterdir() if re.fullmatch(ASSET, path.name)}
        self.assertTrue(set(re.findall(ASSET, page.source)) <= assets)
        self.assertGreater(len(assets), 10)
        for name in assets:
            self.assertEqual(rules[root + name]['Cache-Control'], 'public, max-age=31536000, immutable')
        return page, assets

    def test_hidden_preview(self):
        out, rules = self.stage('--project', 'icepick-preview-example', '--uuid', UUID)
        self.assertEqual({path.name for path in out.iterdir()}, {UUID, '404.html', 'robots.txt', '_headers'})
        self.assertEqual((out / 'robots.txt').read_text(), 'User-agent: *\nDisallow: /\n')
        self.assertIn('Not found.', (out / '404.html').read_text())
        self.assertEqual(rules.pop('/*'), {'X-Robots-Tag': 'noindex, nofollow'})
        page, assets = self.policy(out / UUID, f'/{UUID}/', rules)
        self.assertEqual({path.name for path in (out / UUID).iterdir()}, assets | {'index.html'})
        self.assertTrue(all(path.startswith(f'/{UUID}/') for path in rules))
        self.assertEqual([a['content'] for a in page.select('meta') if a.get('name') == 'robots'], ['noindex,nofollow'])
        self.assertIn(f'<link rel="canonical" href="https://icepick-preview-example.pages.dev/{UUID}/">', page.source)
        self.assertNotRegex(page.source, r'\b(href|src)="/')

    def test_public_root(self):
        # An empty option wins over the environment, as in the workflow.
        out, rules = self.stage('--project', 'icepick-web', '--uuid', '', CF_PAGES_UUID=UUID)
        page, assets = self.policy(out, '/', rules)
        self.assertEqual({path.name for path in out.iterdir()},
                         assets | {'index.html', '404.html', 'robots.txt', 'sitemap.xml', '_headers', '_worker.js', '_routes.json'})
        routes = json.loads((out / '_routes.json').read_text())
        self.assertEqual(routes, {'version': 1, 'include': ['/', '/index.html'], 'exclude': []})
        worker_src = (out / '_worker.js').read_text()
        self.assertNotIn('__ICEPICK_WORKER_CONFIG__', worker_src)
        self.assertIn('https://icepick-web.pages.dev/', worker_src)
        self.assertEqual((out / 'robots.txt').read_text(),
                         'User-agent: *\nAllow: /\nSitemap: https://icepick-web.pages.dev/sitemap.xml\n')
        self.assertEqual(ET.parse(out / 'sitemap.xml').getroot()[0][0].text, 'https://icepick-web.pages.dev/')
        self.assertIn('<link rel="canonical" href="https://icepick-web.pages.dev/">', page.source)
        self.assertNotIn('noindex', page.source + (out / '_headers').read_text())

    def test_settings_from_the_environment(self):
        out, _ = self.stage('--version', '1.2.3', CF_PAGES_PROJECT='icepick-web', CF_PAGES_UUID=UUID,
                            SITE_URL='https://icepick.example')
        source = (out / UUID / 'index.html').read_text()
        self.assertIn('<link rel="canonical" href="https://icepick.example/">', source)
        self.assertIn(RELEASES + 'download/v1.2.3/', source)

    def test_refused(self):
        (self.temp / 'mine').write_text('keep')
        secrets = {'CLOUDFLARE_API_TOKEN': 'cf-secret'}
        for why, args, env in [
            ('--project or CF_PAGES_PROJECT is needed', [], {}),
            ('is not a UUID', ['--project', 'p', '--uuid', '../x'], {}),
            ('is not empty', ['--project', 'p', '--stage-only', self.temp], {}),
            ('FAILED: CLOUDFLARE_ACCOUNT_ID must be in the environment', ['--project', 'p'], secrets),
            ('is not a full release', ['--project', 'p', '--version', 'v1', '--stage-only', self.temp / 'new'], {})
        ]:
            result = run('deploy_pages.py', '--offline', *args, **env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(why, result.stderr)
        self.assertEqual([path.name for path in self.temp.iterdir()], ['mine'])

    def test_check_of_staged_files(self):
        check = run_path(str(SITE / 'deploy_pages.py'))['check']
        (self.temp / UUID).mkdir()
        file = self.temp / UUID / 'index.html'
        for good in ('<a href="#top">', f'<a href="/{UUID}/#top">', '<a href="https://github.com/">'):
            file.write_text(good)
            check(self.temp, UUID)
        for bad, why in [('<a href="/">', 'links to the root'), ("<img src='/a.png'>", 'links to the root'),
                         ('https://private.example.invalid', 'mentions non-public host')]:
            file.write_text(bad)
            with self.assertRaisesRegex(SystemExit, why):
                check(self.temp, UUID)

    def test_deploy_and_live_check(self):
        tools = self.temp / 'bin'
        tools.mkdir()
        log = self.temp / 'log'
        for name, body in [('wrangler', 'echo "wrangler $* | ${GITHUB_TOKEN-none} ${CLOUDFLARE_API_TOKEN}"; ls "$3"'),
                           ('curl', 'for url; do :; done; echo "curl $url"')]:
            (tools / name).write_text(f'#!/bin/bash\n{{ {body}; }} >> "{log}"\n' + (
                '[[ $url == */live/ ]] && printf 200 || printf 404\n' if name == 'curl' else ''))
            (tools / name).chmod(0o755)
        result = run('deploy_pages.py', '--offline', '--latest', LATEST, '--project', 'icepick-web', '--uuid', UUID,
                     '--site-url', 'https://icepick.example/live', PATH=f'{tools}:{os.environ["PATH"]}',
                     GITHUB_TOKEN='gh-secret', CLOUDFLARE_API_TOKEN='cf-secret', CLOUDFLARE_ACCOUNT_ID='cf-account')
        self.assertEqual((result.returncode, result.stderr), (0, ''))
        self.assertNotIn('secret', result.stdout)
        first, *rest = log.read_text().splitlines()
        self.assertRegex(first, r'^wrangler pages deploy /\S+/pages --project-name icepick-web --branch main '
                                r'--commit-dirty=true \| none cf-secret$')
        self.assertEqual(sorted(rest[:4]), sorted(['404.html', '_headers', UUID, 'robots.txt']))
        self.assertEqual(rest[4:], [
                                'curl https://icepick.example/live/', 'curl https://icepick.example/'])

    def test_live_check_gives_up(self):
        verify = run_path(str(SITE / 'deploy_pages.py'))['verify']
        with patch('subprocess.run') as curl, patch('time.sleep') as sleep:
            curl.return_value.stdout = '200'
            with self.assertRaisesRegex(SystemExit, "FAILED: The live site answers"):
                verify(HOME, UUID)
            self.assertEqual(sleep.call_count, 10)
            sleep.reset_mock()
            verify(HOME, '')
            sleep.assert_not_called()


    def test_release_sync_worker(self):
        cfg = json.loads((SITE / 'config/production.json').read_text())
        pub_file = SITE.parent / 'crates/update/src/key.pub'
        if pub_file.exists():
            self.assertEqual(cfg['update_public_key'], pub_file.read_text().strip())
        out, rules = self.stage('--project', 'geticepick', '--site-url', 'https://geticepick.app/')
        res = subprocess.run(
            ['node', str(SITE / 'tests/worker_test.mjs'), str((out / '_worker.js').resolve()),
             str((out / 'index.html').resolve()), rules['/']['Content-Security-Policy']],
            capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

if __name__ == '__main__':
    unittest.main()
