"""Launch the local Hold'em table with: python play_holdem.py"""
import argparse
import json
import random
import secrets
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from pathlib import Path
from agent import decide, load_model
from holdem import CATEGORIES, STREETS, Hand, best_five, card_text, rank_hand


class Match:
    def __init__(self, model):
        self.model = model
        self.deals, self.choices = random.Random(), random.Random()
        self.version, self.number = 0, 0
        self.new_hand((100, 100))

    def new_hand(self, stacks):
        self.number += 1
        self.hand = Hand(stacks, (self.number - 1) % 2, self.deals)
        self.review = []
        self.play_ai()

    def play_ai(self):
        while not self.hand.done and self.hand.actor == 1:
            v = self.hand.observe()
            move, info = decide(v, self.model["logits"], self.choices)
            self.review.append(dict(street=STREETS[v.street], board=list(map(card_text, v.board)), **info))
            self.hand.act(*move)

    def apply(self, command):
        if command.get("version") != self.version:
            raise ValueError("The hand changed. Review the current table.")
        h, action = self.hand, command.get("action")
        if action == "next" and h.done and min(h.stacks) > 0:
            self.new_hand(h.stacks)
        elif action == "restart" and h.done and min(h.stacks) == 0:
            self.number = 0
            self.new_hand((100, 100))
        elif not h.done and h.actor == 0:
            h.act(action, command.get("target"))
            self.play_ai()
        else:
            raise ValueError("That action is unavailable.")
        self.version += 1

    def public_state(self):
        h = self.hand
        s = dict(version=self.version, number=self.number, button=h.button, street=STREETS[h.street],
                 board=list(map(card_text, h.board)), human=list(map(card_text, h.hole[0])),
                 stacks=h.stacks[:], pot=h.pot, done=h.done, showdown=h.showdown,
                 events=h.events[:], trained=self.model["hands"])
        if h.done:
            s.update(ai=list(map(card_text, h.hole[1])), review=self.review, winners=h.winners,
                     net=h.stacks[0] - h.start[0], best=[])
            if h.showdown:
                for cards in h.hole:
                    best = best_five(cards + h.board)
                    s["best"].append({"name": CATEGORIES[rank_hand(best)[0]],
                                      "cards": list(map(card_text, best))})
        else:
            v = h.observe()
            s.update(call=v.call, min_to=v.min_to, max_to=v.max_to, high=v.high_bet)
        return s


def make_handler(match, page, token):
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, payload, kind):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def reply(self, status, data):
            self.send(status, json.dumps(data).encode(), "application/json")

        def do_GET(self):
            if self.path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif self.path == "/state":
                with lock:
                    state = match.public_state()
                self.reply(200, state)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/action" or self.headers.get("X-Table") != token:
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2048:
                    raise ValueError("Invalid request size.")
                cmd = json.loads(self.rfile.read(length))
                if not isinstance(cmd, dict):
                    raise ValueError("Invalid command.")
                with lock:
                    match.apply(cmd)
                    state = match.public_state()
            except (ValueError, TypeError) as e:
                with lock:
                    state = match.public_state()
                self.reply(400, {"error": str(e), "state": state})
            else:
                self.reply(200, state)

        def log_message(self, *args):
            pass
    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    token = secrets.token_hex(16)
    html = Path(__file__).with_name("table.html").read_text(encoding="utf-8").replace("TABLE_TOKEN", token)
    match = Match(load_model())
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(match, html.encode(), token)) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"BluffLab Hold'em: {url}\nPress Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
