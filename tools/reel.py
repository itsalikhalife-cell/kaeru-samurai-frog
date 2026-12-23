"""Vertical comparison reel (1080x1920): the Opus 4.6 clip above, KAERU below.

    .venv/bin/python tools/reel.py

Text and pictures keep 124 px clear on both sides, because Instagram trims the
left and right edge of a 9:16 reel on tall phones (about 50 to 100 px a side).
"""
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OLD, NEW = ROOT / "samurai_frog.mp4", ROOT / "out/kaeru.mp4"
OUT = ROOT / "out/reel_opus46_vs_opus56.mp4"
W, H, X0, BW, BH = 1080, 1920, 124, 832, 468          # canvas, side margin, 16:9 boxes
ROWS = [                                              # top of box, left label, right label
    (396, "Opus 4.6 · February", "Same prompt start of 2026"),
    (962, "Opus 5.6 · December", "Same prompt end of 2026"),
]
PAPER, INK, GREY = (238, 237, 230), (24, 24, 20), (102, 101, 92)
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"

# --- background with the labels -------------------------------------------------
bg = Image.new("RGB", (W, H), PAPER)
d = ImageDraw.Draw(bg)
bold, plain = ImageFont.truetype(FONT, 38, index=1), ImageFont.truetype(FONT, 29, index=0)
for y, left, right in ROWS:
    base = y - 18
    l = d.textbbox((0, 0), left, font=bold, anchor="ls")
    r = d.textbbox((0, 0), right, font=plain, anchor="ls")
    d.text((X0 - l[0], base), left, font=bold, fill=INK, anchor="ls")
    d.text((X0 + BW - r[2], base), right, font=plain, fill=GREY, anchor="ls")
    d.rectangle((X0, y, X0 + BW - 1, y + BH - 1), fill=(0, 0, 0))
png = ROOT / "build/reel_bg.png"
png.parent.mkdir(exist_ok=True)
bg.save(png)

# --- the film is 2.39:1, the box is 16:9: take a 1908 px wide window ------------
# centred, except: slides left for the title (frames 154-202, shot 2 ends at 312)
# and sits further right for the end card (from 2160), where the frog leaves.
x = ("if(gte(n,2160),571,if(lt(n,312),"
     "326-198*st(0,clip((n-154)/48,0,1))*ld(0)*(3-2*ld(0)),326))")
q = "flags=lanczos+accurate_rnd+full_chroma_int+full_chroma_inp"
graph = f"""
[0:v]format=gbrp[bg];
[1:v]scale={BW}:{BH}:{q}:in_color_matrix=bt601:in_range=tv,format=gbrp,
     loop=loop=-1:size=240:start=0,setpts=N/24/TB[old];
[2:v]scale={q}:in_color_matrix=bt709:in_range=tv,format=gbrp,
     crop=1908:1072:x='{x}':y=0,scale={BW}:{BH}:{q}[new];
[bg][old]overlay={X0}:{ROWS[0][0]}:format=gbrp[a];
[a][new]overlay={X0}:{ROWS[1][0]}:format=gbrp:shortest=1,
     scale={q}:out_color_matrix=bt709:out_range=tv,format=yuv420p,
     setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[v]
""".replace("\n", "").replace("     ", "")
tags = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]
subprocess.run([
    "ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-y",
    "-loop", "1", "-framerate", "24", "-i", str(png), "-i", str(OLD), "-i", str(NEW),
    "-filter_complex", graph, "-map", "[v]", "-map", "2:a", "-c:a", "copy",
    "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-maxrate", "20M", "-bufsize", "40M",
    "-profile:v", "high", "-r", "24", "-frames:v", "2352", *tags,
    "-movflags", "+faststart", str(OUT)], check=True)
print(OUT)
