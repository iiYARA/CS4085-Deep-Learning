"""Start the same DrawNet canvas as the notebook using saved models on this computer."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from drawing import DrawingDemo

HERE = Path(__file__).resolve().parent


def make_server(folder, port):
    demo = DrawingDemo(folder)
    source = 'Packaged full run.' if folder.resolve() == (HERE / 'trained_results').resolve() else 'Selected experiment.'
    canvas = demo.html((HERE / 'canvas.html').read_text(encoding='utf-8'), 'local', source)
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>DrawNet</title>'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<style>body{margin:0;padding:12px;background:white}.dn{margin:auto}</style>' + canvas + '</html>')

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, mime, body):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/':
                self.reply(200, 'text/html; charset=utf-8', page.encode())
            elif self.path == '/favicon.ico':
                self.reply(204, 'image/x-icon', b'')
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != '/predict':
                self.send_error(404)
                return
            if self.headers.get_content_type() != 'application/json':
                self.send_error(415)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                length = 0
            if not 0 < length <= 512_000:
                self.send_error(413)
                return
            result = demo.payload(self.rfile.read(length))
            self.reply(400 if 'error' in result else 200, 'application/json', json.dumps(result).encode())

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=HERE / 'trained_results')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    with make_server(args.results_dir, args.port) as server:
        print(f'Open http://127.0.0.1:{server.server_port} in your browser. Press Ctrl+C to stop.', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
