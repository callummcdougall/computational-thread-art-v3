"""Numbered comparison sheet from photo-like views: python experiments/collage.py OUT COLS "label=name" ... (name 'her_mona' = her piece)."""
import sys
from PIL import Image, ImageDraw, ImageFont
out, cols, items = sys.argv[1], int(sys.argv[2]), [a.split("=") for a in sys.argv[3:]]
special = {"her_mona": "outputs/_logs/her/mona_ring_photo.png"}
f = ImageFont.load_default(size=22); H = 720; rows = -(-len(items) // cols)
s = Image.new("RGB", ((H + 10) * cols, (H + 36) * rows), (30, 30, 30)); d = ImageDraw.Draw(s)
for k, (label, n) in enumerate(items):
    i = Image.open(special.get(n, f"outputs/{n}/{n}_photo.png")).convert("RGB").resize((H, H), Image.LANCZOS)
    x, y = (k % cols) * (H + 10), (k // cols) * (H + 36); s.paste(i, (x, y + 34)); d.text((x + 5, y + 4), label, fill=(255, 255, 255), font=f)
s.save(f"outputs/comparisons/{out}.jpg", quality=88)
