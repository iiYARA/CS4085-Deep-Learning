"""Optional browser check: pip install playwright, then playwright install chromium."""
import argparse
import csv
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from app import make_server


def draw_house(page):
    box = page.locator('#dn-canvas').bounding_box()
    def stroke(*points):
        def xy(p): return (box['x'] + p[0] * box['width'], box['y'] + p[1] * box['height'])
        page.mouse.move(*xy(points[0]))
        page.mouse.down()
        for p in points[1:]:
            page.mouse.move(*xy(p), steps=5)
        page.mouse.up()
    stroke((.13,.48),(.48,.17),(.86,.48),(.12,.48))
    stroke((.22,.48),(.22,.80),(.78,.80),(.78,.48))
    stroke((.45,.79),(.45,.61),(.56,.61),(.56,.79))
    stroke((.28,.55),(.38,.55),(.38,.64),(.28,.64),(.28,.55))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--chromium', help='Use an existing Chromium executable instead of the Playwright download.')
    cli.add_argument('--screenshots', type=Path, help='Optionally save desktop and mobile views.')
    args = cli.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with make_server(PROJECT / 'trained_results', 0) as server, sync_playwright() as p:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f'http://127.0.0.1:{server.server_port}'
        browser = p.chromium.launch(executable_path=args.chromium)
        try:
            page = browser.new_page(viewport={'width':1030, 'height':900}, reduced_motion='reduce')
            errors, sent = [], []
            page.on('pageerror', lambda err: errors.append(str(err)))
            page.on('request', lambda r: sent.append(r.post_data_json) if r.url.endswith('/predict') else None)
            page.goto(url)
            assert page.locator('#dn-predict').is_disabled()
            assert page.locator('#dn-target option').count() == 11
            page.select_option('#dn-target', 'house')
            draw_house(page)
            page.wait_for_function("document.querySelectorAll('.dn-model:not(.is-empty)').length === 3")
            page.click('#dn-predict')
            page.wait_for_function("document.querySelector('#dn-status').textContent === '' && document.querySelector('#dn-match').textContent.includes('house')")
            assert sent and all(set(data) == {'strokes'} for data in sent)
            assert len(sent[-1]['strokes']) == 4
            assert page.locator('.dn-model li').count() == 9
            with (PROJECT / 'trained_results' / 'results.csv').open(newline='') as f:
                expected = [f"{float(row['accuracy']):.2%}" for row in csv.DictReader(f)]
            assert all(value in card for value, card in zip(expected, page.locator('.dn-stats').all_text_contents()))
            if args.screenshots:
                page.screenshot(path=str(args.screenshots / 'demo.png'), full_page=True)
            before = page.locator('.dn-top-name').all_text_contents()
            page.select_option('#dn-target', 'fish')
            assert page.locator('.dn-top-name').all_text_contents() == before
            assert 'fish' in page.locator('#dn-match').inner_text()
            page.click('#dn-shuffle')
            assert page.locator('#dn-target').input_value() not in ('', 'fish')
            with page.expect_response(lambda r: r.url.endswith('/predict')):
                page.click('#dn-undo')
            assert len(sent[-1]['strokes']) == 3
            page.click('#dn-clear')
            page.wait_for_function("document.querySelectorAll('.dn-model.is-empty').length === 3")
            assert page.locator('#dn-undo').is_disabled()
            # Exercise a touch pointer on a small viewport, not just desktop mouse events.
            mobile = browser.new_page(viewport={'width':390, 'height':844}, has_touch=True, is_mobile=True)
            mobile.on('pageerror', lambda err: errors.append(str(err)))
            mobile.goto(url)
            assert mobile.evaluate('document.documentElement.scrollWidth <= innerWidth')
            c = mobile.locator('#dn-canvas').bounding_box()
            mobile.touchscreen.tap(c['x'] + c['width']/2, c['y'] + c['height']/2)
            mobile.wait_for_function("document.querySelectorAll('.dn-model:not(.is-empty)').length === 3")
            mobile.locator('#dn-clear').tap()
            mobile.wait_for_function("document.querySelectorAll('.dn-model.is-empty').length === 3")
            if args.screenshots:
                mobile.screenshot(path=str(args.screenshots / 'mobile.png'), full_page=True)
            assert not errors, errors
            print('PASS: three real models, honest scores, free draw, class selection, suggestions, Predict, Undo, Clear and mobile touch.')
            print('House sketch:', before)
        finally:
            browser.close()
            server.shutdown()


if __name__ == '__main__':
    main()
