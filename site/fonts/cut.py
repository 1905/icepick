"""Cuts the fonts of the landing page down to the characters, weights and features it uses. Run it only when build.py says that a character is missing, or when a new weight is needed.
Needs fonttools and brotli:  python3 -m venv /tmp/cut && /tmp/cut/bin/pip install fonttools brotli && /tmp/cut/bin/python site/fonts/cut.py
The full fonts stay next to this file. cut/fonts.json says what is in each cut font; build.py checks the page against it."""
import hashlib,json
from pathlib import Path
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
D=Path(__file__).resolve().parent
ALL=''.join(map(chr,range(32,127)))+'\u00a0’‘“”–—…·×' # all of ASCII and the usual punctuation, so a later edit of a text finds its letters
# the letters of the first screen travel inside the page itself, everything else comes from the files below
SCREEN='Run one of two uncensored models on a private, rented RTX 5090. Copy Copied Select Download for Mac Windows Linux You pay only for the GPU, by the hour, directly to the provider. Test version Models Speed App Agents Privacy GPU prices Skip to content'
FONTS={'head':('bigshoulders',ALL,{'wght':(700,850),'opsz':(25,72)}),'say':('hanken',ALL,{'wght':(400,650)}),'type':('jetbrains',ALL,{'wght':(400,600)}),
 'first-say':('hanken',SCREEN,{'wght':(400,650)}),'first-type':('jetbrains','$ curl -fsSL https://github.com/1905/icepick/releases/latest/download/install-mac.sh | bash',{'wght':400})}
known={}
for name,(source,chars,axes) in FONTS.items():
    f=TTFont(D/f'{source}.woff2'); o=subset.Options(); o.layout_features=[] if source=='jetbrains' else ['kern','liga','ccmp']; o.hinting=False; o.name_IDs=[]; o.glyph_names=False; o.notdef_outline=False; o.drop_tables+=['STAT']
    s=subset.Subsetter(o); s.populate(text=chars); s.subset(f); instancer.instantiateVariableFont(f,axes,inplace=True)
    for t in ('MVAR','prep','gasp'):
        if t in f: del f[t]
    f.flavor='woff2'; out=D/'cut'/f'{name}.woff2'; f.save(out); b=out.read_bytes()
    known[name]={'sha256':hashlib.sha256(b).hexdigest(),'characters':''.join(map(chr,sorted(f.getBestCmap())))}; print(name,len(b),'bytes',len(known[name]['characters']),'characters')
(D/'cut/fonts.json').write_text(json.dumps(known,indent=1,ensure_ascii=False)+'\n')
