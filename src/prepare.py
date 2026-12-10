import argparse,subprocess
from pathlib import Path
import cv2
import numpy as np
from pipeline import preprocess

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['extract','resize']); p.add_argument('source'); p.add_argument('output'); a=p.parse_args(); src=Path(a.source); dst=Path(a.output); dst.mkdir(parents=True,exist_ok=True)
    if src.resolve()==dst.resolve(): p.error('Use a separate output folder')
    if a.mode=='extract':
        subprocess.run(['ffmpeg','-n','-i',str(src),str(dst/'frame_%08d.png')],check=True)
    else:
        for f in sorted(src.iterdir()):
            if f.suffix.lower() not in {'.png','.jpg','.jpeg'}: continue
            img=cv2.imdecode(np.fromfile(f,dtype=np.uint8),cv2.IMREAD_COLOR);
            if img is None: raise ValueError(f'Unreadable image: {f}')
            ok,encoded=cv2.imencode(f.suffix,preprocess(img))
            if not ok: raise IOError(f'Cannot save {f.name}')
            encoded.tofile(dst/f.name)
if __name__=='__main__': main()
