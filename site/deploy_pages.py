#!/usr/bin/env python3
"""Build the production landing page and deploy it to Cloudflare Pages. Requires Python 3.11, Node and curl.

With --uuid the page is a hidden preview under /<uuid>/ and the root answers 404. Without it the page is public at the root.
CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID come from the environment. GITHUB_TOKEN reads releases of a private repository."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urljoin

SITE = Path(__file__).resolve().parent
UUID = r'[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}'
SECRETS = ('CLOUDFLARE_API_TOKEN', 'CLOUDFLARE_ACCOUNT_ID')
# Without a 404.html, Pages answers every unknown path with the start page.
NOT_FOUND = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>404</title><body style="background:#050711;'
             'color:#9aa5be;font:16px system-ui;display:grid;place-items:center;min-height:90vh">Not found.</body></html>\n')


def stop(reason):
    sys.exit(f'FAILED: {reason}')


def build(args, out):
    command = [sys.executable, '-B', SITE / 'build.py', 'production', '--out', out, '--site-url', args.site_url]
    for name in ('version', 'latest'):
        if getattr(args, name):
            command += [f'--{name}', getattr(args, name)]
    if args.offline:
        command.append('--offline')
    if subprocess.run(command, stdout=subprocess.DEVNULL).returncode:
        stop('The site did not build')


def stage(out, to, uuid, site_url=""):
    """Lay out the Pages directory. Pages compresses by itself, so the .gz and .br files stay behind."""
    rules = json.loads((out / 'headers.json').read_text())
    root = f'/{uuid}/' if uuid else '/'
    page = to / uuid
    page.mkdir(parents=True, exist_ok=True)
    # Pages joins the values when two rules set the same header, so each header has exactly one rule for a path.
    blocks = [('/*', {'X-Robots-Tag': 'noindex, nofollow'})] if uuid else []
    blocks += [(root, rules['index.html']), (root + 'index.html', rules['index.html'])]
    for path in sorted((out / 'www').iterdir()):
        if path.suffix in ('.gz', '.br') or uuid and path.name in ('robots.txt', 'sitemap.xml'):
            continue
        shutil.copyfile(path, page / path.name)
        if path.name != 'index.html':
            blocks.append((root + path.name, rules.get(path.name, rules['hashed'])))
    if uuid:
        (to / 'robots.txt').write_text('User-agent: *\nDisallow: /\n')
        index = page / 'index.html'
        charset = b'<meta charset="utf-8">'
        index.write_bytes(index.read_bytes().replace(charset, charset + b'<meta name="robots" content="noindex,nofollow">', 1))
    (to / '404.html').write_text(NOT_FOUND)
    (to / '_headers').write_text('\n'.join(
        f'{path}\n' + ''.join(f'  {key}: {value}\n' for key, value in headers.items()) for path, headers in blocks))
    if not uuid:
        config = json.loads((SITE / 'config/production.json').read_text())
        repo = config['release_repo']
        worker_config = {
            'repo': repo,
            'latestUrl': config['latest'].replace('{release_repo}', repo),
            'publicKey': config['update_public_key'],
            'siteUrl': site_url or config['site_url'],
            'indexHeaders': rules['index.html'],
        }
        worker = (SITE / 'pages_worker.js').read_text().replace(
            '__ICEPICK_WORKER_CONFIG__', json.dumps(worker_config, separators=(',', ':')), 1)
        (to / '_worker.js').write_text(worker)
        (to / '_routes.json').write_text(json.dumps(
            {'version': 1, 'include': ['/', '/index.html'], 'exclude': []}, separators=(',', ':')) + '\n')


def check(to, uuid):
    for path in to.rglob('*'):
        if not path.is_file():
            continue
        name, data = path.relative_to(to), path.read_bytes()
        if b'http://localhost:' in data.lower() or b'.invalid' in data.lower():
            stop(f'{name} mentions non-public host')
        if uuid and name.parts[0] == uuid and re.search(rb'\b(href|src|srcset)=["\']/(?!%s/)' % uuid.encode(), data):
            stop(f'{name} links to the root instead of /{uuid}/')


def deploy(to, project, work):
    wrangler = shutil.which('wrangler')
    command = [wrangler] if wrangler else ['npx', '--yes', 'wrangler@4']
    command += ['pages', 'deploy', to, '--project-name', project, '--branch', 'main', '--commit-dirty=true']
    env = {key: value for key, value in os.environ.items() if key not in ('GITHUB_TOKEN', 'GH_TOKEN')}
    # wrangler leaves its own files in the working directory.
    if subprocess.run(command, cwd=work, env=env).returncode:
        stop('wrangler did not deploy')


def verify(site_url, uuid):
    wanted = {site_url: '200'}
    if uuid:
        wanted[urljoin(site_url, '/')] = '404'
    for _ in range(10):
        # Cloudflare refuses the user agent of urllib.
        got = {url: subprocess.run(['curl', '-sS', '-m', '15', '-o', '/dev/null', '-w', '%{http_code}', url],
                                   stdout=subprocess.PIPE, text=True).stdout for url in wanted}
        if got == wanted:
            return
        time.sleep(3)
    stop(f'The live site answers {got}, not {wanted}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project', default=os.environ.get('CF_PAGES_PROJECT'), help='Pages project (CF_PAGES_PROJECT)')
    parser.add_argument('--uuid', default=os.environ.get('CF_PAGES_UUID', ''),
                        help='Folder of the hidden preview, empty for the public root (CF_PAGES_UUID)')
    parser.add_argument('--site-url', default=os.environ.get('SITE_URL'),
                        help='Public address (SITE_URL). Default: the pages.dev address of the project')
    parser.add_argument('--version', help='Release X.Y.Z. Default: the latest one')
    parser.add_argument('--latest', help='Local release manifest, for tests')
    parser.add_argument('--offline', action='store_true', help='Skip the checks of the release files')
    parser.add_argument('--stage-only', type=Path, metavar='DIR', help='Write the Pages directory here and do not deploy')
    args = parser.parse_args()
    if not args.project:
        parser.error('--project or CF_PAGES_PROJECT is needed')
    if args.uuid and not re.fullmatch(UUID, args.uuid):
        stop(f'{args.uuid!r} is not a UUID')
    args.site_url = args.site_url or urljoin(f'https://{args.project}.pages.dev/', args.uuid)
    args.site_url = args.site_url.rstrip('/') + '/'
    if args.stage_only:
        if args.stage_only.exists() and any(args.stage_only.iterdir()):
            stop(f'{args.stage_only} is not empty')
    elif missing := [name for name in SECRETS if not os.environ.get(name)]:
        stop(f'{" and ".join(missing)} must be in the environment')
    with tempfile.TemporaryDirectory(prefix='icepick-pages-') as temp:
        out, to = Path(temp) / 'dist', args.stage_only or Path(temp) / 'pages'
        build(args, out)
        stage(out, to, args.uuid, args.site_url)
        check(to, args.uuid)
        if args.stage_only:
            print(f'staged {args.site_url} in {to}')
            return
        deploy(to, args.project, temp)
    verify(args.site_url, args.uuid)
    print(f'live: {args.site_url}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        stop(error)
