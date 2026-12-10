"""Validate existing normalized YOLO labels and create reproducible manifests."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def validate_labels(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        if len(values) != 5 or not all(math.isfinite(v) for v in values):
            raise ValueError(f'{path}:{number}: expected class x y w h')
        cls, x, y, w, h = values
        if cls != 0 or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f'{path}:{number}: invalid plate label')
        # Edge vehicles may have annotations extending beyond the visible frame.
        x1, y1, x2, y2 = max(0, x-w/2), max(0, y-h/2), min(1, x+w/2), min(1, y+h/2)
        rows.append([0, (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1])
    return rows


def inventory(folder):
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    if not images:
        raise ValueError(f'No images: {folder}')
    records = []
    for image in images:
        label = image.with_suffix('.txt')
        if not label.is_file():
            raise ValueError(f'Missing label: {label}')
        boxes = validate_labels(label)
        frame = read_image(image)
        if frame is None:
            raise ValueError(f'Unreadable image: {image}')
        records.append((image, label, image.name.split('.avi')[0], hashlib.sha256(image.read_bytes()).hexdigest(), len(boxes)))
    return records


def build(train_source, test_source, output, seed=2023, val_fraction=0.2):
    if output.exists():
        raise ValueError(f'Output already exists; choose a new directory: {output}')
    if not 0 < val_fraction < 1:
        raise ValueError('val_fraction must be between 0 and 1')
    train, test = inventory(train_source), inventory(test_source)
    if {r[3] for r in train} & {r[3] for r in test}:
        raise ValueError('Identical images found in training and test sources')
    test_groups = {r[2] for r in test}
    excluded = [r for r in train if r[2] in test_groups]
    train = [r for r in train if r[2] not in test_groups]
    groups = sorted({r[2] for r in train})
    if len(groups) < 2:
        raise ValueError('At least two source videos required for a grouped split')
    random.Random(seed).shuffle(groups)
    val_groups = set(groups[:max(1, min(len(groups)-1, round(len(groups)*val_fraction)))])
    splits = {'train': [r for r in train if r[2] not in val_groups], 'val': [r for r in train if r[2] in val_groups], 'test': test}
    # Prevent the same recorded video from crossing any evaluation boundary.
    if {r[2] for r in train} & {r[2] for r in test}:
        raise ValueError('Source video overlaps training and held-out test set')
    report = {'seed': seed, 'split_unit': 'source video', 'excluded_train_images_from_test_videos': len(excluded), 'preprocessing': 'grayscale, target=960x540 (input already resized); boxes clipped to frame', 'splits': {}}
    output.mkdir(parents=True)
    for split, records in splits.items():
        image_dir = output/'images'/split
        label_dir = output/'labels'/split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for image, label, _, _, _ in records:
            frame = read_image(image)
            if frame.shape[:2] not in {(540, 960), (1080, 1920)}:
                raise ValueError(f'Expected 1920x1080 or 960x540 image: {image}: {frame.shape}')
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode('.png', frame)
            if not ok:
                raise IOError(f'Cannot encode {image}')
            encoded.tofile(image_dir/(image.stem+'.png'))
            normalized = '\n'.join(' '.join(f'{v:.12g}' for v in row) for row in validate_labels(label))
            (label_dir/(image.stem+'.txt')).write_text(normalized+'\n' if normalized else '', encoding='utf-8')
        report['splits'][split] = {'images': len(records), 'boxes': sum(r[4] for r in records), 'videos': len({r[2] for r in records})}
    config = {split: str((output/'images'/split).resolve()).replace('\\', '/') for split in splits}
    config.update(nc=1, names=['plate'])
    (output/'cctv.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (output/'manifest.json').write_text(json.dumps({s: [{'source': str(r[0]), 'sha256': r[3], 'video': r[2]} for r in rows] for s, rows in splits.items()}, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-source', type=Path, default=ROOT/'data/raw/train_val_source')
    p.add_argument('--test-source', type=Path, default=ROOT/'data/raw/test_source')
    p.add_argument('--output', type=Path, default=ROOT/'data/prepared')
    p.add_argument('--seed', type=int, default=2023)
    p.add_argument('--val-fraction', type=float, default=.2)
    a = p.parse_args()
    print(json.dumps(build(a.train_source, a.test_source, a.output.resolve(), a.seed, a.val_fraction), indent=2))
