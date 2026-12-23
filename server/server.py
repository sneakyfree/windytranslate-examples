#!/usr/bin/env python3
"""A small self-hosted translation server for one Windstorm Labs pair model.

CTranslate2 (int8) for speed, the model's own tokenizer, standard-library HTTP.
Your text never leaves the machine.

  POST /translate   {"text": "..."}  ->  {"translation": "...", "model": "...", "sentences": n}
                    plus "unreadable": ["@", ...] when the text has characters this model does not have (often @, €, emoji):
                    they are missing or wrong in the translation
  GET  /model       licence, attribution and catalogue page of the served model
  GET  /health      {"status": "ok"}

Env: MODEL_REPO (e.g. WindyTranslate/translate-en-fr), CT2_DIR (converted
model, default /models/ct2), PORT (default 8080), THREADS (default 4).
"""
import json
import os
import re
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

import ctranslate2
from transformers import AutoTokenizer

REPO = os.environ["MODEL_REPO"]
CT2_DIR = os.environ.get("CT2_DIR", "/models/ct2")
PORT = int(os.environ.get("PORT", "8080"))
MAX_CHARS = 5000
MAX_BYTES = 64 * 1024  # room for MAX_CHARS in any script, JSON escapes included

tokenizer = AutoTokenizer.from_pretrained(os.environ.get("TOKENIZER_DIR", REPO))
translator = ctranslate2.Translator(CT2_DIR, device="cpu", compute_type="int8",
                                    intra_threads=int(os.environ.get("THREADS", "4")))
lock = Lock()
INFO = {"repo": REPO, "page": f"https://windytranslate.com/models/{REPO.split('/', 1)[1]}"}
try:
    INFO.update(json.load(open(os.path.join(CT2_DIR, "windy_model.json"))))
except OSError:
    pass


# A full stop that ends no sentence: a title or short form, an initial ("J. Smith"), a list number, a German date ("3. Oktober").
SHORT = re.compile(r"(?:^|[\s(\"'«„“¿¡])(?:[Mm]rs?|[Mm]s|[Dd]ra?|[Pp]rof|[Ss]ra?|[Ss]rta|[Ss]t|[Mm]me|[Mm]lle|vs|bzw|ca|[Nn]r|approx|[Ff]ig|[^\W\d_a-zà-ÿ]|(?:[^\W\d_]\.)+[^\W\d_])\.$|^\d{1,3}\.$")
DAY = re.compile(r"(?:^|\s)\d{1,2}\.$")
MONTH = re.compile(r"(?:Januar|Jänner|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember)\b")
# "ab der 4. Stunde", "im 2. Stock": a number after one of these words and before a noun is German for "fourth", not the end of a sentence.
ORDINAL = re.compile(r"(?:^|\s)(?:de[rmns]|die|das|am|im|ins|zum|zur|ab|vom|beim|bis|jede[mnrs]?|(?:ihr|sein|mein|unser|ein)(?:e[mnrs]?)?)\s\d{1,2}\.$", re.I)
NOUN = re.compile(r"(?!(?:Kannst|Können|Könnt|Kann|Kommst|Kommt|Kommen|Wo|Wann|Was|Wer|Wie|Warum|Viele|Vielen|Mit|Hast|Habt|Haben|Hat|Bist|Seid|Sind|Ist|Wird|Werden|Muss|Müssen|Soll|Sollen|Darf|Geht|Gibt|Bis|Bei|Im|Am|In|An|Auf|Von|Zu|Für|Nach|Vor|Wenn|Falls|Also|Leider|Ja|Nein|Okay|Hallo|Liebe|Viel|Alles|Heute|Morgen|Gestern|Jetzt|Hier|Dort|Da|Ihre|Mein|Meine|Unser|Unsere|Ein|Eine|Er|Sie|Es|Wir|Ich|Ihr|Das|Der|Die|Dann|Danach|Und|Aber|Danke|Bitte|He|She|It|We|You|They|Then|The|This|That|My|And|But|Ela|Ele|Eles|Eu|Nós|Os|As|Depois|Mas|Il|Elle|Ils|Nous|Vous|Je|Le|La|Les|Mais|Puis)\b)[A-ZÄÖÜ][a-zäöüß]")


def _join_short(parts):
    """Pieces cut after "Dr." or "3." are put back together; small models translate "Dr." alone into nonsense."""
    out = []
    for p in parts:
        if out and (SHORT.search(out[-1]) or DAY.search(out[-1]) and MONTH.match(p) or ORDINAL.search(out[-1]) and NOUN.match(p)):
            out[-1] += " " + p
        else:
            out.append(p)
    return out


# A comma or colon counts only with a space behind it: "1,083", "10:30" and "https://" stay whole, and so do "1 000" and "5 kg".
LONGEST = 400  # characters; a model that gets much more in one piece leaves most of it out and does not say so
CUTS = [re.compile(p) for p in (r"(?<=[;:,])\s+|(?<=[，；：、])\s*", r"(?<!\s)\s+(?=(?:and|but|so|because|then|und|aber|dann|weil|et|mais|puis|y|pero|e|mas|porque)\s)", r"(?<![\s\d])\s+(?!\d)")]


def _cut_long(part):
    """A sentence over LONGEST is cut near its middle: at a comma, else before "and", else at a space."""
    if len(part) <= LONGEST:
        return [part]
    for cut in CUTS:
        at = [m for m in cut.finditer(part) if len(part) * 0.2 < m.start() < len(part) * 0.8]
        if at:
            m = min(at, key=lambda m: abs(m.start() - len(part) / 2))
            return _cut_long(part[:m.start()]) + _cut_long(part[m.end():])
    return [part]


def split(text):
    """One sentence per input: small pair models drop or invent sentences when
    given a whole paragraph. Line breaks are kept."""
    lines = text.split("\n")
    return [[piece for s in _join_short([s for s in re.split(r"(?<=[.!?])\s+|(?<=[。！？])\s*", line.strip()) if s.strip()]) for piece in _cut_long(s)] for line in lines]


def unreadable(text):
    """The pieces of the text that are not in the model's vocabulary, each once."""
    pieces = [t for t in tokenizer.tokenize(text) if tokenizer.convert_tokens_to_ids(t) == tokenizer.unk_token_id]
    return list(dict.fromkeys(t.replace("\u2581", "") for t in pieces))


def translate(text):
    lines = split(text)
    flat = [s for line in lines for s in line]
    if not flat:
        return "", 0
    tokens = [tokenizer.convert_ids_to_tokens(tokenizer.encode(s)) for s in flat]
    with lock:
        results = translator.translate_batch(tokens, beam_size=4, max_decoding_length=256)
    outs = iter(tokenizer.decode(tokenizer.convert_tokens_to_ids(r.hypotheses[0]), skip_special_tokens=True)
                for r in results)
    return "\n".join(" ".join(next(outs) for _ in line) for line in lines), len(flat)


class Handler(BaseHTTPRequestHandler):
    timeout = 30  # seconds a silent or slow client may hold a thread

    def _send(self, code, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"status": "ok"})
        if self.path == "/model":
            return self._send(200, INFO)
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/translate":
            return self._send(404, {"error": "not found"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if size > MAX_BYTES:
                self.close_connection = True  # the body is not read
                return self._send(413, {"error": f"send at most {MAX_BYTES} bytes"})
            body = json.loads(self.rfile.read(max(size, 0)))
            text = body.get("text") if isinstance(body, dict) else None
            if not isinstance(text, str) or not text.strip() or len(text) > MAX_CHARS:
                raise ValueError
        except ValueError:  # also JSON and UTF-8 errors
            return self._send(400, {"error": f"send JSON {{\"text\": \"...\"}} with 1-{MAX_CHARS} characters"})
        try:
            out, n = translate(text)
            lost = unreadable(text)
        except Exception as e:  # the type only: a message can quote the text
            print(f"translate failed: {type(e).__name__}", flush=True)
            return self._send(500, {"error": "translation failed"})
        self._send(200, {"translation": out, "model": REPO, "sentences": n, **({"unreadable": lost} if lost else {})})

    def log_message(self, fmt, *args):  # no request text in logs
        pass


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # PID 1 in a container: stop promptly
    print(f"serving {REPO} on :{PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
