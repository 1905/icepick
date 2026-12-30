"""Draws background.png, the picture in the window of the disk image: draw.py <the finished landing page, one .html file>.

The page itself draws it, with its mountain, its lettering and its ice, so the two never look different. The page is not in this
repository. Needs playwright with chromium, about 15 seconds, and no graphics card. The places of the icons are in layout.py.
"""

import asyncio
import re
import sys
import tempfile
from pathlib import Path

from PIL import Image
from playwright.async_api import async_playwright

HERE = Path(__file__).parent
page = Path(sys.argv[1]).read_text()
# Taller than the window, so nothing is empty when somebody makes it larger. Two points of the display for each one: 144 dots per inch.
W, H, SHARP = 680, 460, 2


def swap(old, new):
    global page
    if page.count(old) != 1:
        sys.exit(f"The page has changed: {old!r} is there {page.count(old)} times")
    page = page.replace(old, new)


# The summit stands between the two icons, closer than on the page, and the left side is as bright as the right one.
swap("W*(W<500?.65:W<900?.79:.754)", "W*.6")
swap("H*(W<620?.2:W<900?.27:.277)", "H*.2")
swap("Math.max(W*1.18,H*1.85)", "W*1.56")
swap("smoothstep(.29,.745,s.x)", "smoothstep(-.35,.5,s.x)")
swap("(1.-.5*smoothstep(.54,.86,s.y))", "1.")
brand = re.search(r'<svg class="brand".*?</svg>', page, re.DOTALL)[0]
BARE = f".view{{height:{H}px!important;min-height:0!important}}.top,.hero,.veil,.skip{{display:none!important}}"

# The names under the icons are black. So the cut of the ice is above them: from 306 at the left edge to 258 at the right one.
COVER = f"""<!doctype html><meta charset="utf-8"><style>
*{{margin:0}} body{{width:{W}px;height:{H}px;overflow:hidden;background:#03060e;color:#f4fbff}}
img,.top{{position:absolute;left:0;top:0;width:{W}px;height:{H}px}} .brand{{position:absolute;left:28px;top:24px;width:128px;height:auto}}
</style><img src="mountain.png"><svg class="top" viewBox="0 0 {W} {H}"><defs>
<linearGradient id="night" x2="0" y2="1"><stop stop-color="#020613" stop-opacity=".55"/><stop offset=".3" stop-color="#020613" stop-opacity="0"/></linearGradient>
<radialGradient id="dark"><stop stop-color="#020613" stop-opacity=".62"/><stop offset="1" stop-color="#020613" stop-opacity="0"/></radialGradient>
<linearGradient id="ice" x2="0" y2="1"><stop stop-color="#f6fbfe"/><stop offset=".4" stop-color="#e6f2f9"/><stop offset="1" stop-color="#d3e6f2"/></linearGradient>
</defs><rect width="{W}" height="{H}" fill="url(#night)"/><ellipse cx="338" cy="236" rx="130" ry="56" fill="url(#dark)"/>
<polygon points="0,306 {W},258 {W},{H} 0,{H}" fill="url(#ice)"/>
<polygon points="258,236 376,228 366,211 418,234" fill="#fff"/><polygon points="258,236 418,234 368,259 377,242" fill="#6cfcff"/></svg>{brand}"""


async def main():
    async with async_playwright() as play:
        browser = await play.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        tab = await browser.new_page(viewport={"width": W, "height": 620}, device_scale_factor=SHARP, reduced_motion="reduce")
        with tempfile.TemporaryDirectory() as folder:
            work, only = Path(folder), {"x": 0, "y": 0, "width": W, "height": H}
            (work / "page.html").write_text(page)
            (work / "cover.html").write_text(COVER)
            await tab.goto(f"file://{work}/page.html")
            await tab.add_style_tag(content=BARE)
            await tab.wait_for_timeout(10_000)
            await tab.screenshot(path=work / "mountain.png", clip=only)
            await tab.goto(f"file://{work}/cover.html")
            await tab.wait_for_timeout(300)
            await tab.screenshot(path=work / "all.png", clip=only)
            Image.open(work / "all.png").convert("RGB").save(HERE / "background.png", dpi=(72 * SHARP, 72 * SHARP), optimize=True)
        await browser.close()


asyncio.run(main())
