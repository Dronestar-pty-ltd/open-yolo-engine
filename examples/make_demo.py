# SPDX-License-Identifier: AGPL-3.0-only
"""Create wholly synthetic data, with different training/validation images."""
import io
from pathlib import Path
import random
import zipfile
from PIL import Image, ImageDraw

def make_demo(root: Path):
    root.mkdir(parents=True,exist_ok=True)
    rng=random.Random(17)
    with zipfile.ZipFile(root/"dataset.zip","w",zipfile.ZIP_DEFLATED) as z:
        for split,count in [("train",8),("val",4)]:
            for i in range(count):
                im=Image.new("RGB",(96,96),(rng.randint(5,40),rng.randint(5,40),rng.randint(5,40)))
                x=rng.randint(8,48); y=rng.randint(8,48); w=24; h=20
                ImageDraw.Draw(im).rectangle((x,y,x+w-1,y+h-1),fill=(245,205,60))
                buf=io.BytesIO(); im.save(buf,format="PNG")
                name=f"{split}{i}"
                z.writestr(f"images/{split}/{name}.png",buf.getvalue())
                z.writestr(f"labels/{split}/{name}.txt",f"0 {(x+w/2)/96} {(y+h/2)/96} {w/96} {h/96}\n")
                if split=="val" and i==0: im.save(root/"image.png")
    return root/"dataset.zip",root/"image.png"

if __name__=="__main__":
    import sys
    make_demo(Path(sys.argv[1]))
