#!/usr/bin/env python3
"""Translate text with the best Windstorm Labs pair model, locally.

  pip install -r requirements.txt
  python3 translate.py en fr "Where is the train station?"

The model is downloaded once from Hugging Face, then everything runs on your
machine. Multi-sentence text is split into sentences first: small translation
models drop or invent sentences when a whole paragraph is one input.
"""
import re
import sys

try:
    from transformers import MarianMTModel, MarianTokenizer
except ImportError:
    sys.exit("First install what this needs: pip install -r python/requirements.txt")

from find_model import candidates, load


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


def sentences(text):
    """A simple splitter: sentence-ending punctuation followed by a space."""
    whole = _join_short([s for s in re.split(r"(?<=[.!?])\s+|(?<=[。！？])\s*", text.strip()) if s.strip()])
    return [piece for s in whole for piece in _cut_long(s)]


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")  # Windows writes a file in a Western code page: Russian would stop the program
    src, tgt, text = sys.argv[1], sys.argv[2], " ".join(sys.argv[3:])
    found = [m for m in candidates(load(), src, tgt) if m.get("library") == "transformers"]
    if not found:
        sys.exit(f"No transformers model for {src} -> {tgt}; see https://windytranslate.com/languages "
                 "(some pairs ship as CTranslate2 builds, see ../server)")
    m = found[0]
    if m.get("multiTarget"):
        sys.exit(f"{m['repo']} is multi-target; see its page for the >>xxx<< target token: "
                 f"https://windytranslate.com/models/{m['id']}")
    sub = {"subfolder": m["subfolder"]} if m.get("subfolder") else {}
    tok = MarianTokenizer.from_pretrained(m["repo"], **sub)
    model = MarianMTModel.from_pretrained(m["repo"], **sub)
    for line in text.split("\n"):  # line breaks are kept
        parts = sentences(line)
        if not parts:
            print()
            continue
        # Many models have no "@", "€" or emoji: those characters are missing or wrong in the translation.
        lost = [t.replace("\u2581", "") for p in parts for t in tok.tokenize(p) if tok.convert_tokens_to_ids(t) == tok.unk_token_id]
        if lost:
            print(f"[this model cannot read: {' '.join(dict.fromkeys(lost))}. Check the translation.]", file=sys.stderr)
        batch = tok(parts, return_tensors="pt", padding=True)
        out = model.generate(**batch, num_beams=4, max_new_tokens=256)
        print(" ".join(tok.batch_decode(out, skip_special_tokens=True)))
    print(f"\n[{m['repo']} | {m.get('licence')} | https://windytranslate.com/models/{m['id']}]", file=sys.stderr)


if __name__ == "__main__":
    main()
