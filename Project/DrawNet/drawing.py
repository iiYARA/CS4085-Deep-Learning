"""Stroke rendering and three-model inference, shared by the notebook and local canvas."""
import csv
import json
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MODEL_FILES = {'M0': 'm0_float.tflite', 'M1': 'm1_float.tflite', 'M2': 'm2_int8.tflite'}
LABELS = {'M0': 'M0 baseline', 'M1': 'M1 augmented', 'M2': 'M2 INT8'}
COLORS = {'M0': '#00b894', 'M1': '#257de0', 'M2': '#f47230'}


def render_strokes(strokes, side=28):
    """Fit the strokes to a square, draw round lines, then downsample to a Quick, Draw!-style bitmap."""
    if not isinstance(strokes, list) or not strokes:
        raise ValueError('Draw something on the canvas first.')
    if len(strokes) > 300:
        raise ValueError('Too many strokes. Clear the canvas and try a simpler sketch.')
    points, total = [], 0
    for stroke in strokes:
        if (not isinstance(stroke, list) or len(stroke) != 2
                or not all(isinstance(row, list) for row in stroke)
                or not stroke[0] or len(stroke[0]) != len(stroke[1])):
            raise ValueError('Each stroke needs matching x and y coordinates.')
        total += len(stroke[0])
        if total > 20000:
            raise ValueError('This drawing has too many points.')
        p = np.asarray(stroke, dtype=np.float64)
        if p.ndim != 2 or not np.isfinite(p).all() or np.abs(p).max() > 1e6:
            raise ValueError('Invalid drawing coordinates.')
        points.append(p)
    all_points = np.hstack(points)
    low = all_points.min(axis=1, keepdims=True)
    extent = (all_points.max(axis=1, keepdims=True) - low)
    scale = 255 / float(extent.max()) if extent.max() else 1
    offset = (256 - extent * scale) / 2
    # A 16-unit line, padding on both sides, and 8x supersampling keep thin strokes visible.
    big = side * 8
    k = big / (256 + 2 * 16 + 16)
    radius = 8 * k
    canvas = Image.new('L', (big, big), 0)
    pen = ImageDraw.Draw(canvas)
    for p in points:
        coords = [tuple(c) for c in (((p - low) * scale + offset + 24) * k).T]
        if len(coords) > 1:
            pen.line(coords, fill=255, width=max(1, round(2 * radius)))
        for x, y in coords:
            pen.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
    return (np.asarray(canvas.resize((side, side), Image.Resampling.BOX), dtype=np.float32) / 255)[..., None]


def open_lite(path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        except (ImportError, AttributeError) as error:
            raise ImportError('Install ai-edge-litert or use the training requirements, then rerun the demo.') from error
    model = Interpreter(model_path=str(path), num_threads=1)
    model.allocate_tensors()
    return model


def sketch_scores(model, image):
    i, o = model.get_input_details()[0], model.get_output_details()[0]
    x = image[None]
    if np.issubdtype(i['dtype'], np.integer):
        scale, zero = i['quantization']
        limits = np.iinfo(i['dtype'])
        x = np.clip(np.rint(x / scale + zero), limits.min, limits.max)
    model.set_tensor(i['index'], x.astype(i['dtype']))
    model.invoke()
    scores = model.get_tensor(o['index'])[0].astype(np.float32)
    if np.issubdtype(o['dtype'], np.integer):
        scale, zero = o['quantization']
        scores = (scores - zero) * scale
    return scores


class DrawingDemo:
    def __init__(self, folder):
        folder = Path(folder)
        self.classes = json.loads((folder / 'classes.json').read_text(encoding='utf-8'))
        config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        if len(set(self.classes)) != 10 or config['classes'] != self.classes:
            raise ValueError('The class list must match the experiment configuration.')
        self.quick = config['quick_run']
        with (folder / 'results.csv').open(encoding='utf-8', newline='') as stream:
            self.rows = {r['model']: r for r in csv.DictReader(stream)}
        self.models = {}
        self.lock = threading.Lock()
        for key, filename in MODEL_FILES.items():
            path = folder / filename
            if not np.isclose(path.stat().st_size / 1024, float(self.rows[key]['size_KiB'])):
                raise ValueError(f'{filename} does not match results.csv. Use files from the same run.')
            model = open_lite(path)
            if model.get_output_details()[0]['shape'][-1] != len(self.classes):
                raise ValueError(f'{filename} does not match classes.json.')
            self.models[key] = model

    def classify(self, strokes):
        image = render_strokes(strokes)
        models = []
        with self.lock:
            for key, model in self.models.items():
                scores = sketch_scores(model, image)
                top = [{'name': self.classes[i], 'score': float(scores[i])} for i in np.argsort(-scores, kind='stable')[:3]]
                models.append({'id': key, 'top': top, 'tied': top[0]['score'] == top[1]['score']})
        return {'models': models, 'preview': np.rint(image[..., 0] * 255).astype(int).tolist()}

    def payload(self, text):
        try:
            value = json.loads(text)
            if not isinstance(value, dict):
                raise ValueError('Expected an object with pen strokes.')
            return self.classify(value.get('strokes'))
        except (ValueError, TypeError, OverflowError) as error:
            return {'error': str(error)}

    def html(self, template, transport, source):
        cards = []
        for key, r in self.rows.items():
            prefix = 'Pipeline check only' if self.quick else 'Held-out test'
            stats = (f"{prefix}: {float(r['accuracy']):.2%} accuracy · {float(r['size_KiB']):.1f} KiB · "
                     f"{float(r['latency_median_ms']):.3f} ms median CPU invoke")
            cards.append(dict(id=key, label=LABELS[key], color=COLORS[key], stats=stats))
        variables = {'__CLASSES__': self.classes, '__MODELS__': cards, '__TRANSPORT__': transport,
                     '__RUN_LABEL__': 'Pipeline check only.' if self.quick else source}
        for tag, value in variables.items():
            template = template.replace(tag, json.dumps(value).replace('<', r'\u003c'))
        return template
