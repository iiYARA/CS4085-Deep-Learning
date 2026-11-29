"""Rebuild the official held-out split and score all three packaged models. No retraining."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from drawing import DrawingDemo, sketch_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True, type=Path, help='Folder with the ten official .npy class files.')
    args = parser.parse_args()
    folder = PROJECT / 'trained_results'
    demo = DrawingDemo(folder)
    cfg = json.loads((folder / 'config.json').read_text())
    seed, per_class = cfg['seed'], cfg['samples_per_class']
    images, labels, seen = [], [], set()
    for label, name in enumerate(demo.classes):
        raw = np.load(args.data_dir / (name + '.npy'), mmap_mode='r', allow_pickle=False)
        assert raw.ndim == 2 and raw.shape[1] == 784 and raw.dtype == np.uint8
        count = 0
        for i in np.random.default_rng(seed + label).permutation(len(raw)):
            drawing = raw[i]
            fingerprint = hashlib.sha256(drawing.tobytes()).digest()
            if not drawing.any() or fingerprint in seen:
                continue
            seen.add(fingerprint)
            images.append(drawing.copy())
            labels.append(label)
            count += 1
            if count == per_class:
                break
        assert count == per_class
    y = np.array(labels)
    _, rem = train_test_split(np.arange(len(y)), test_size=.30, stratify=y, random_state=seed)
    _, test = train_test_split(rem, test_size=.50, stratify=y[rem], random_state=seed)
    x_test = np.array(images)[test].reshape(-1, 28, 28, 1).astype(np.float32) / 255
    for name, model in demo.models.items():
        predicted = [sketch_scores(model, x).argmax() for x in x_test]
        acc, f1 = accuracy_score(y[test], predicted), f1_score(y[test], predicted, average='macro')
        print(f"{name}: {sum(y[test] == predicted)} / {len(test)}, accuracy {acc:.6%}, macro F1 {f1:.6f}")
        np.testing.assert_allclose([acc, f1], [float(demo.rows[name][s]) for s in ('accuracy','macro_f1')],
                                   atol=1e-12, rtol=0)


if __name__ == '__main__':
    main()
