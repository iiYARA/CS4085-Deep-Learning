"""Regression checks against the shipped TFLite models and the self-contained notebook."""
import ast
import json
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from drawing import DrawingDemo, render_strokes, sketch_scores


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = DrawingDemo(PROJECT / 'trained_results')
        cls.house = [[[0, 50, 100], [45, 0, 45]], [[12, 12, 88, 88], [40, 100, 100, 40]]]

    def test_position_and_size_do_not_change_input(self):
        a = render_strokes(self.house)
        moved = [[[2 * x + 19 for x in xs], [2 * y + 68 for y in ys]] for xs, ys in self.house]
        self.assertEqual(a.shape, (28, 28, 1))
        self.assertGreater(a.max(), .9)
        self.assertEqual(a[0, 0, 0], 0)
        np.testing.assert_array_equal(a, render_strokes(moved))

    def test_invalid_and_empty_drawings(self):
        for bad in (None, [], [[[], []]], [[[1, 2], [3]]], [[[float('nan')], [3]]], [[[1e30], [0]]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_strokes(bad)
        for text in ['not JSON', '[]', '{"strokes":[]}']:
            self.assertIn('error', self.demo.payload(text))

    def test_real_models_scores_and_preview(self):
        out = self.demo.classify(self.house)
        x = render_strokes(self.house)
        np.testing.assert_array_equal(np.rint(x[..., 0] * 255), out['preview'])
        self.assertEqual([m['id'] for m in out['models']], ['M0', 'M1', 'M2'])
        for m in out['models']:
            scores = sketch_scores(self.demo.models[m['id']], x)
            top = np.argsort(-scores, kind='stable')[:3]
            self.assertEqual([self.demo.classes[i] for i in top], [t['name'] for t in m['top']])
            np.testing.assert_allclose(scores[top], [t['score'] for t in m['top']])
            self.assertAlmostEqual(float(scores.sum()), 1, delta=.03)
        m2 = self.demo.models['M2']
        self.assertEqual(m2.get_input_details()[0]['dtype'], np.int8)
        self.assertEqual(m2.get_output_details()[0]['dtype'], np.int8)

    def test_self_contained_colab_cells_use_the_same_implementation(self):
        cells = json.loads((PROJECT / 'DrawNet.ipynb').read_text(encoding='utf-8'))['cells']
        code = {c['id']: ''.join(c['source']) for c in cells if c['cell_type'] == 'code'}
        self.assertEqual(code['demo_render'].strip(), (PROJECT / 'drawing.py').read_text(encoding='utf-8').strip())
        template = ast.literal_eval(ast.parse(code['demo_app']).body[0].value)
        self.assertEqual(template.strip(), (PROJECT / 'canvas.html').read_text(encoding='utf-8').strip())
        for key, cell in code.items():
            compile(cell, key, 'exec')
        for unused in ['__CLASSES__', '__MODELS__', '__RUN_LABEL__', '__TRANSPORT__']:
            self.assertNotIn(unused, self.demo.html(template, 'local', 'Packaged full run.'))


if __name__ == '__main__':
    unittest.main()
