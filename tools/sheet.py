#!/usr/bin/env python3
"""Contact sheet: tools/sheet.py OUT.jpg IMG [IMG...] [--cols N] [--w PX]   (labels = file stem)"""
import sys, os
from PIL import Image, ImageDraw, ImageFont
a = sys.argv[1:]; cols = 0; w = 480
def opt(n, d):
    global a
    if n in a: i = a.index(n); v = int(a[i+1]); a = a[:i] + a[i+2:]; return v
    return d
cols = opt('--cols', 0); w = opt('--w', 480); out, files = a[0], a[1:]
ims = [Image.open(f).convert('RGB') for f in files]
h = max(int(w * i.height / i.width) for i in ims); n = len(ims); cols = cols or min(n, max(1, 1920 // w)); rows = -(-n // cols)
S = Image.new('RGB', (cols * w, rows * h), (20, 20, 20)); d = ImageDraw.Draw(S); f = ImageFont.truetype('/System/Library/Fonts/Menlo.ttc', max(12, w // 30))
for k, (im, p) in enumerate(zip(ims, files)):
    x, y = (k % cols) * w, (k // cols) * h; S.paste(im.resize((w, int(w * im.height / im.width)), Image.LANCZOS), (x, y))
    t = os.path.splitext(os.path.basename(p))[0]; d.rectangle([x, y, x + 8 + d.textlength(t, font=f), y + f.size + 6], fill=(0, 0, 0)); d.text((x + 4, y + 2), t, font=f, fill=(255, 220, 80))
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); S.save(out, quality=88); print(out, S.size)
