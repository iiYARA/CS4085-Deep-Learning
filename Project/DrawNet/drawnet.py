"""Command-line entry point for the experiment in DrawNet.ipynb."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true', help='Run a small pipeline check, not a research experiment.')
    parser.add_argument('--no-ablation', action='store_true', help='Skip the four extra validation training runs.')
    args = parser.parse_args()
    os.environ['DRAWNET_QUICK'] = str(int(args.quick))
    os.environ['DRAWNET_ABLATION'] = str(int(not args.no_ablation))
    os.environ['DRAWNET_DEMO'] = '0'
    os.environ.setdefault('MPLBACKEND', 'Agg')
    notebook = Path(__file__).with_name('DrawNet.ipynb')
    cells = json.loads(notebook.read_text(encoding='utf-8'))['cells']
    variables = {'__name__': '__main__'}
    for cell in cells:
        if cell['cell_type'] == 'code' and cell['id'] not in ('demo_render', 'demo_app'):
            print(f"Running: {cell['id']}", flush=True)
            exec(compile(''.join(cell['source']), f"{notebook.name}:{cell['id']}", 'exec'), variables)
    print(f'Open this run in the local canvas: python app.py --results-dir "{variables["OUT"]}"')


if __name__ == '__main__':
    main()
