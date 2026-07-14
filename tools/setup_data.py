#!/usr/bin/env python
# ------------------------------------------------------------------------
# Deformable DETR
# One-shot setup: download the pretrained checkpoint and the coco_mini images.
# ------------------------------------------------------------------------
"""
Prepare everything needed to run the demo / eval / benchmark configs on a
freshly cloned repo:

  1. downloads the official R50 Deformable DETR checkpoints (base + all four
     variants) into their per-variant exps/ directories
  2. downloads the coco_mini images referenced by the vendored annotation
     files in data/coco_mini/annotations into data/coco_mini/{train2017,val2017}

The coco_mini annotation JSONs are committed to the repo, so the image URLs
(coco_url) are read straight from them - no external dataset copy required.

Usage:
    python tools/setup_data.py                     # all checkpoints + all images
    python tools/setup_data.py --only base         # just the base checkpoint
    python tools/setup_data.py --only box_refine two_stage
    python tools/setup_data.py --skip-checkpoint
    python tools/setup_data.py --skip-images
"""
import argparse
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Official model-zoo checkpoints (Google Drive ids from README.md). Each variant
# has its own architecture, so each gets its own pretrained checkpoint / directory.
CHECKPOINTS = {
    'base': (
        '1nDWZWHuRwtwGden77NLM9JoWe-YisJnA',
        Path('exps/r50_deformable_detr/checkpoint.pth'),
    ),
    'single_scale': (
        '1WEjQ9_FgfI5sw5OZZ4ix-OKk-IJ_-SDU',
        Path('exps/r50_deformable_detr_single_scale/checkpoint.pth'),
    ),
    'single_scale_dc5': (
        '1m_TgMjzH7D44fbA-c_jiBZ-xf-odxGdk',
        Path('exps/r50_deformable_detr_single_scale_dc5/checkpoint.pth'),
    ),
    'box_refine': (
        '1JYKyRYzUH7uo9eVfDaVCiaIGZb5YTCuI',
        Path('exps/r50_deformable_detr_plus_iterative_bbox_refinement/checkpoint.pth'),
    ),
    'two_stage': (
        '15I03A7hNTpwuLNdfuEmW9_taZMNVssEp',
        Path('exps/r50_deformable_detr_plus_iterative_bbox_refinement_plus_plus_two_stage/checkpoint.pth'),
    ),
}

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / 'data' / 'coco_mini'
SPLITS = {
    'train2017': 'instances_train2017.json',
    'val2017': 'instances_val2017.json',
}


def download_checkpoints(only=None):
    try:
        import gdown
    except ImportError:
        sys.exit('[checkpoint] gdown is required: pip install gdown')
    for name, (gid, rel_path) in CHECKPOINTS.items():
        if only and name not in only:
            continue
        dst = REPO_ROOT / rel_path
        if dst.exists():
            print(f'[checkpoint] {name}: already present ({dst}) — delete to re-download')
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f'[checkpoint] {name}: downloading to {dst} ...')
        gdown.download(id=gid, output=str(dst), quiet=False)
    print('[checkpoint] done')


def _fetch(args):
    url, dst = args
    if dst.exists() and dst.stat().st_size > 0:
        return True
    try:
        urllib.request.urlretrieve(url, dst)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f'[images] failed {url}: {exc}')
        return False


def download_images(workers):
    for split, ann_name in SPLITS.items():
        ann_path = DATA_ROOT / 'annotations' / ann_name
        if not ann_path.exists():
            sys.exit(f'[images] missing annotation file: {ann_path}')
        img_dir = DATA_ROOT / split
        img_dir.mkdir(parents=True, exist_ok=True)

        images = json.load(open(ann_path))['images']
        jobs = [(im['coco_url'], img_dir / im['file_name']) for im in images]
        print(f'[images] {split}: {len(jobs)} images -> {img_dir}')

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_fetch, jobs))

        ok = sum(results)
        print(f'[images] {split}: {ok}/{len(jobs)} available')
        if ok != len(jobs):
            print(f'[images] WARNING: {len(jobs) - ok} {split} images missing')


def main():
    parser = argparse.ArgumentParser(description='Download checkpoints + coco_mini images')
    parser.add_argument('--skip-checkpoint', action='store_true')
    parser.add_argument('--skip-images', action='store_true')
    parser.add_argument('--only', nargs='+', choices=list(CHECKPOINTS),
                        help='download only these checkpoint(s); default = all variants')
    parser.add_argument('--workers', type=int, default=16,
                        help='parallel image downloads')
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    if not args.skip_checkpoint:
        download_checkpoints(only=args.only)
    if not args.skip_images:
        download_images(args.workers)
    print('Setup complete.')


if __name__ == '__main__':
    main()
