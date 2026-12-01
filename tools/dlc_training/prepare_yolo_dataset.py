"""Export existing dense DLC labels without changing image or keypoint identity.

YOLO requires an object box in addition to keypoints. This experiment uses the
envelope of all projected geometry features, expanded 10%, as an approximate
object box. Invalid keypoints remain unsupervised, not negative examples.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from project_store import atomic_json, file_digest


def encode_label(xy, valid, image_size):
    xy = np.asarray(xy, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    size = np.asarray(image_size, dtype=np.float64)
    if xy.shape != (valid.size, 2) or not np.isfinite(xy).all():
        raise ValueError('Expected finite projected geometry for every feature')
    if not valid.any() or np.any(size <= 0):
        raise ValueError('Positive image dimensions and supervised points required')
    if np.any((xy[valid] < 0) | (xy[valid] > size)):
        raise ValueError('Supervised keypoints outside the image')
    lower, upper = xy.min(axis=0), xy.max(axis=0)
    center, extent = (lower + upper) / 2, (upper - lower) * 1.1
    lower = np.clip(center - extent / 2, 0, size)
    upper = np.clip(center + extent / 2, 0, size)
    if np.any(upper <= lower):
        raise ValueError('Degenerate object bounding box')
    box = np.r_[(lower + upper) / (2 * size), (upper - lower) / size]
    points = np.zeros((len(valid), 3), dtype=np.float64)
    points[valid, :2] = xy[valid] / size
    points[valid, 2] = 2
    return np.r_[0, box, points.ravel()]


def prepare(inputs, output):
    manifest = json.loads((inputs / 'input-manifest.json').read_text())
    with np.load(inputs / 'input-labels.npz', allow_pickle=False) as archive:
        labels = {key: archive[key] for key in archive.files}
    rows = manifest['images']
    names = labels['feature_names'].tolist()
    if len(set(names)) != len(names) or len(rows) != len(labels['keypoint_xy']):
        raise ValueError('Invalid feature or image identities')
    selected = [i for i, row in enumerate(rows)
                if row['split'] in ('training', 'development') and labels['label_valid'][i].any()]
    frame_splits = {}
    for index in selected:
        row = rows[index]
        frame = int(row['id'].rsplit('-', 1)[1])
        if row['split'] == 'training' and (540 <= frame <= 900 or frame in (20, 60, 100, 140)):
            raise ValueError(f'Held-out frame entered training: {row}')
        if frame_splits.setdefault(frame, row['split']) != row['split']:
            raise ValueError('Synchronized views split across train and validation')
    output.mkdir(parents=True, exist_ok=False)
    counts = {}
    exported = []
    for index in selected:
        row = rows[index]
        group = {'training': 'train', 'development': 'val'}[row['split']]
        image = inputs / 'images' / (row['id'] + '.png')
        with Image.open(image) as opened:
            size = opened.size
        encoded = encode_label(labels['keypoint_xy'][index], labels['label_valid'][index], size)
        image_target = output / 'images' / group / image.name
        label_target = output / 'labels' / group / (row['id'] + '.txt')
        image_target.parent.mkdir(parents=True, exist_ok=True)
        label_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, image_target)
        np.savetxt(label_target, encoded[None], fmt='%.12g')
        restored = np.loadtxt(label_target)[5:].reshape(len(names), 3)
        valid = labels['label_valid'][index]
        np.testing.assert_array_equal(restored[:, 2] > 0, valid)
        np.testing.assert_allclose(restored[valid, :2] * size, labels['keypoint_xy'][index][valid], atol=1e-6)
        if file_digest(image) != file_digest(image_target):
            raise ValueError('Image bytes changed')
        counts[group] = counts.get(group, 0) + 1
        exported.append({**row, 'source_index': index, 'image_sha256': file_digest(image_target)})
    config = {'path': output.resolve().as_posix(), 'train': 'images/train', 'val': 'images/val',
              'names': {0: 'benchy'}, 'kpt_shape': [len(names), 3], 'flip_idx': list(range(len(names)))}
    # JSON is a YAML subset; use YAML suffix for the official loader.
    atomic_json(output / 'dataset.yaml', config)
    atomic_json(output / 'export-report.json', {'counts': counts, 'feature_names': names,
        'images': exported, 'source_inputs': str(inputs.resolve()),
        'source_labels_sha256': file_digest(inputs / 'input-labels.npz'),
        'source_manifest_sha256': file_digest(inputs / 'input-manifest.json'),
        'box_method': 'All projected geometry features envelope, expanded 10%, clipped to image',
        'visibility': '2=supervised original label; 0=unknown, excluded from coordinate loss',
        'augmentation_constraint': 'Disable horizontal and vertical flips; this object has no mirror keypoint mapping',
        'reference_semantics': 'Automatically fitted labels, not empirical ground truth'})
    print(json.dumps(counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    prepare(args.inputs, args.output)
