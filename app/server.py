"""
Asdak Eh? - a small local server for the sarcasm demo.

Run:    uv run python app/server.py
Check:  uv run python app/server.py --check
"""
import argparse
import json
import sys
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

MAX_CHARS = 400


class Handler(SimpleHTTPRequestHandler):
    predictor = None
    lock = Lock()

    def reply(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # el saf7a betes'al hena el awel: el model gahez wala la2
    def do_GET(self):
        if self.path == "/api/health":
            return self.reply(200, {"live": self.predictor is not None})
        super().do_GET()

    def do_POST(self):
        if self.path != "/api/predict":
            return self.reply(404, {"error": "Not found."})
        if self.predictor is None:
            return self.reply(503, {"error": "The model file is missing. See app/README.md."})
        try:
            size = min(int(self.headers.get("Content-Length", 0)), 20000)
            tweet = str(json.loads(self.rfile.read(size))["tweet"]).strip()[:MAX_CHARS]
            with self.lock:
                result = self.predictor.predict(tweet)
        except ValueError as error:
            message = str(error) if "Arabic" in str(error) else "Could not read that tweet."
            return self.reply(400, {"error": message})
        except (KeyError, TypeError):
            return self.reply(400, {"error": "Could not read that tweet."})
        self.reply(200, result)

    def log_message(self, *args):
        pass


def load_predictor():
    from predictor import MODEL_FILE, Predictor

    if not MODEL_FILE.exists():
        print(f"Model file not found: {MODEL_FILE}")
        print("The game still works. To write your own tweets, see app/README.md.")
        return None
    print("Loading the model...")
    return Predictor()


# ben2aren el model hena b natayego 3ala Colab, aashan net2aked en kol haga rakba sah
def run_check(predictor):
    rows = json.loads((APP_DIR / "check.json").read_text(encoding="utf-8"))
    diffs, flips = [], 0
    for row in rows:
        prob = predictor.predict(row["tweet"])["prob"]
        diffs.append(abs(prob - row["prob"]))
        flips += (prob >= 0.5) != (row["prob"] >= 0.5)
    print(f"Tweets: {len(rows)} | Different answers: {flips} | Largest score difference: {max(diffs):.3f}")
    ok = flips <= 1 and max(diffs) < 0.05
    print("OK: this is the same model we tested." if ok else "Not matching: check the model file.")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Asdak Eh? sarcasm demo")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--check", action="store_true", help="compare this model with the saved results")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    Handler.predictor = load_predictor()
    if args.check:
        sys.exit(0 if Handler.predictor and run_check(Handler.predictor) else 1)

    # 127.0.0.1 ya3ni el app byeshtaghal 3ala el gehaz da bas
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(APP_DIR / "web")))
    url = f"http://localhost:{args.port}"
    print(f"Asdak Eh? is ready: {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Bye!")


if __name__ == "__main__":
    main()
