# ------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""
Single-image inference demo for Deformable DETR with bounding-box visualization.

Example:
    python demo.py \
        --resume exps/r50_deformable_detr/checkpoint.pth \
        --image path/to/image.jpg \
        --output demo_output.jpg \
        --threshold 0.3
"""
import argparse

import matplotlib
matplotlib.use('Agg')  # headless-friendly backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import torchvision.transforms as T
from PIL import Image

from main import get_args_parser as get_main_args_parser
from models import build_model
from util.misc import nested_tensor_from_tensor_list


# COCO 2017 class names indexed by the 91-way category id used by the model.
# "N/A" entries are unused ids in the official COCO label space.
COCO_CLASSES = [
    'N/A', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A',
    'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse',
    'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack',
    'umbrella', 'N/A', 'N/A', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis',
    'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'N/A', 'wine glass',
    'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
    'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table', 'N/A',
    'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'N/A', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush',
]


def get_demo_args_parser():
    parser = argparse.ArgumentParser('Deformable DETR inference demo', add_help=False)
    parser.add_argument('--image', type=str, required=True,
                        help='path to the input image')
    parser.add_argument('--output', type=str, default='demo_output.jpg',
                        help='path to save the visualization')
    parser.add_argument('--threshold', type=float, default=0.3,
                        help='minimum confidence score to display a detection')
    return parser


def build_transform():
    # Mirrors the val-time preprocessing in datasets/coco.py:
    # resize the shorter side to 800 (cap long side at 1333) then normalize.
    return T.Compose([
        T.Resize(800, max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def run_demo(demo_args, main_args):
    device = torch.device(main_args.device)

    model, _, postprocessors = build_model(main_args)
    model.to(device)
    model.eval()

    assert main_args.resume, '--resume must point to a checkpoint'
    checkpoint = torch.load(main_args.resume, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=False)

    image = Image.open(demo_args.image).convert('RGB')
    transform = build_transform()
    tensor = transform(image).to(device)
    samples = nested_tensor_from_tensor_list([tensor])

    outputs = model(samples)

    # Original image size (h, w) so boxes come back in pixel coordinates.
    orig_w, orig_h = image.size
    target_sizes = torch.tensor([[orig_h, orig_w]], device=device)
    results = postprocessors['bbox'](outputs, target_sizes)[0]

    scores = results['scores'].cpu()
    labels = results['labels'].cpu()
    boxes = results['boxes'].cpu()

    keep = scores >= demo_args.threshold
    scores, labels, boxes = scores[keep], labels[keep], boxes[keep]

    fig, ax = plt.subplots(1, figsize=(12, 9))
    ax.imshow(image)
    cmap = plt.get_cmap('tab20')
    for score, label, box in zip(scores, labels, boxes):
        xmin, ymin, xmax, ymax = box.tolist()
        color = cmap(int(label) % 20)
        ax.add_patch(patches.Rectangle(
            (xmin, ymin), xmax - xmin, ymax - ymin,
            fill=False, color=color, linewidth=2))
        cls_id = int(label)
        name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)
        ax.text(xmin, ymin, f'{name}: {score:.2f}',
                fontsize=10, color='white',
                bbox=dict(facecolor=color, alpha=0.7, pad=1, edgecolor='none'))
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(demo_args.output, bbox_inches='tight', dpi=150)
    plt.close(fig)

    print(f'Detected {int(keep.sum())} objects above threshold {demo_args.threshold}')
    print(f'Saved visualization to {demo_args.output}')


if __name__ == '__main__':
    demo_args, remaining = get_demo_args_parser().parse_known_args()
    main_args = get_main_args_parser().parse_args(remaining)
    run_demo(demo_args, main_args)
