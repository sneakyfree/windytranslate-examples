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

from transformers import MarianMTModel, MarianTokenizer

from find_model import candidates, load


# A full stop that ends no sentence: a title or short form, an initial ("J. Smith"), a list number, a German date ("3. Oktober").
SHORT = re.compile(r"(?:^|[\s(\"'«„“¿¡])(?:[Mm]rs?|[Mm]s|[Dd]ra?|[Pp]rof|[Ss]ra?|[Ss]rta|[Ss]t|[Mm]me|[Mm]lle|vs|bzw|ca|[Nn]r|approx|[Ff]ig|[^\W\d_a-zà-ÿ]|(?:[^\W\d_]\.)+[^\W\d_])\.$|^\d{1,3}\.$")
DAY = re.compile(r"(?:^|\s)\d{1,2}\.$")
MONTH = re.compile(r"(?:Januar|Jänner|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember)\b")


def _join_short(parts):
    """Pieces cut after "Dr." or "3." are put back together; small models translate "Dr." alone into nonsense."""
    out = []
    for p in parts:
        if out and (SHORT.search(out[-1]) or DAY.search(out[-1]) and MONTH.match(p)):
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def sentences(text):
    """A simple splitter: sentence-ending punctuation followed by a space."""
    return _join_short([s for s in re.split(r"(?<=[.!?])\s+|(?<=[。！？])\s*", text.strip()) if s.strip()])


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
    print(f"\n[{m['repo']} · {m.get('licence')} · https://windytranslate.com/models/{m['id']}]", file=sys.stderr)


if __name__ == "__main__":
    main()
