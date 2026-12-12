# SPDX-License-Identifier: AGPL-3.0-only
"""Create wholly synthetic data, with different training/validation images."""
import io
from pathlib import Path
import random
import zipfile
from PIL import Image, ImageDraw

def rectangle(rng):
    im = Image.new("RGB", (96, 96), tuple(rng.randint(5, 40) for _ in range(3)))
    x, y, w, h = rng.randint(8, 48), rng.randint(8, 48), 24, 20
    ImageDraw.Draw(im).rectangle((x, y, x + w - 1, y + h - 1), fill=(245, 205, 60))
    return im, {"x": x, "y": y, "width": w, "height": h}

def make_demo(root: Path, *, train_count=8, val_count=4):
    root.mkdir(parents=True,exist_ok=True)
    rng=random.Random(17)
    with zipfile.ZipFile(root/"dataset.zip","w",zipfile.ZIP_DEFLATED) as z:
        for split,count in [("train",train_count),("val",val_count)]:
            for i in range(count):
                im, box = rectangle(rng)
                x, y, w, h = (box[name] for name in ("x", "y", "width", "height"))
                buf=io.BytesIO(); im.save(buf,format="PNG")
                name=f"{split}{i}"
                z.writestr(f"images/{split}/{name}.png",buf.getvalue())
                z.writestr(f"labels/{split}/{name}.txt",f"0 {(x+w/2)/96} {(y+h/2)/96} {w/96} {h/96}\n")
                if split=="val" and i==0: im.save(root/"image.png")
    return root/"dataset.zip",root/"image.png"

if __name__=="__main__":
    import sys
    make_demo(Path(sys.argv[1]))
