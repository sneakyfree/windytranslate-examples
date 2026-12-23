"""python3 -m unittest discover -s tests   (standard library only: the model libraries are replaced by stand-ins)"""
import http.client
import importlib.util
import json
import os
import sys
import threading
import types
import unittest
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def row(repo, src, tgt, chrf=None, **kw):
    return {"task": "translation", "repo": repo, "id": repo, "src": src, "tgt": tgt,
            "score": {"chrf": chrf} if chrf is not None else None, **kw}


class FindModel(unittest.TestCase):
    def setUp(self):
        self.fm = load("python/find_model.py", "find_model")

    def repos(self, models, src, tgt):
        return [m["repo"] for m in self.fm.candidates(models, src, tgt)]

    def test_a_defect_or_a_copy_is_never_offered(self):
        models = [row("bad", "en", "jap", 90, defect="Not usable"), row("copy", "en", "jap", 80, duplicateOf="good"),
                  row("good", "en", "jap", 20)]
        self.assertEqual(self.repos(models, "en", "jap"), ["good"])

    def test_best_score_first_and_unscored_last(self):
        self.assertEqual(self.repos([row("none", "en", "fr"), row("low", "en", "fr", 10), row("high", "en", "fr", 60)],
                                    "en", "fr"), ["high", "low", "none"])

    def test_code_case_does_not_matter(self):
        self.assertEqual(self.repos([row("zh", "de", "ZH", 5)], "DE", "zh"), ["zh"])


class Translate(unittest.TestCase):
    def test_without_the_libraries_it_says_what_to_install(self):
        import subprocess
        code = "import sys; sys.modules['transformers'] = None; sys.path.insert(0, 'python'); sys.argv = ['x', 'en', 'fr', 'hi']; import translate"
        p = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True)
        self.assertEqual((p.returncode, p.stderr.strip()), (1, "First install what this needs: pip install -r python/requirements.txt"))


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["MODEL_REPO"] = "Org/model"
        class Tok:
            from_pretrained = classmethod(lambda c, *_: c())
            encode = staticmethod(lambda s: [s]); convert_ids_to_tokens = staticmethod(lambda x: x)
            convert_tokens_to_ids = staticmethod(lambda x: "?" if x in ("@", "\u2581€") else x)
            unk_token_id = "?"
            tokenize = staticmethod(lambda s: s.split())
            decode = staticmethod(lambda x, skip_special_tokens: f"<{x[0]}>")
        class Tr:
            def __init__(self, *a, **k): pass
            def translate_batch(self, tokens, **k):
                if any("BOOM" in t[0] for t in tokens): raise RuntimeError("failed on: " + tokens[0][0])
                return [types.SimpleNamespace(hypotheses=[t]) for t in tokens]
        sys.modules["ctranslate2"] = types.SimpleNamespace(Translator=Tr)
        sys.modules["transformers"] = types.SimpleNamespace(AutoTokenizer=Tok)
        cls.mod = load("server/server.py", "server_example")
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), cls.mod.Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown(); cls.srv.server_close()

    def post(self, body, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_port, timeout=5)
        c.putrequest("POST", "/translate")
        for k, v in (headers or {"Content-Length": str(len(body))}).items():
            c.putheader(k, v)
        c.endheaders(); c.send(body)
        r = c.getresponse(); out = r.status, json.loads(r.read()); c.close()
        return out

    def test_translates_and_keeps_lines(self):
        self.assertEqual(self.post(json.dumps({"text": "One. Two.\n\nThree"}).encode()),
                         (200, {"translation": "<One.> <Two.>\n\n<Three>", "model": "Org/model", "sentences": 3}))

    def test_a_title_or_a_date_ends_no_sentence(self):
        for text, want in [("Dr. Silva is here. Ask her.", 2), ("Am 3. Oktober ist Feiertag.", 1), ("Der Unterricht fällt ab der 4. Stunde aus.", 1), ("Wir landen am 14. Kannst du uns abholen?", 2), ("I am 5. He is 6.", 2), ("I have 5. He has 6.", 2), ("1. Open it.", 1)]:
            self.assertEqual(self.post(json.dumps({"text": text}).encode())[1]["sentences"], want, text)

    def test_a_number_a_time_or_a_link_is_never_cut(self):
        for middle in ("1,083 dollars", "10:30", "3,5 percent", "https://example.com/a,b", "1 000 euros", "5 kg", "+49 30 5550 1237", "12;30"):
            for before in (380, 395, 400, 405, 420):
                word = "ab" * 9 + " "
                text = (word * 60)[:before].strip() + " " + middle + " " + (word * 60)[:before].strip()
                got = self.mod.split(text)[0]
                self.assertGreater(len(got), 1)
                self.assertTrue(any(middle in g for g in got), (middle, got))
                self.assertEqual(" ".join(got), text)

    def test_characters_the_model_does_not_have_are_named(self):
        status, body = self.post(json.dumps({"text": "ana @ home, \u2581€ 5 @"}).encode())
        self.assertEqual((status, body["unreadable"]), (200, ["@", "€"]))

    def test_odd_bodies_are_a_400(self):
        for body in (b"", b"null", b"[]", b'"x"', b"5", b"{", b"\xff\xfe", b"{}", b'{"text": 5}', b'{"text": " "}'):
            self.assertEqual(self.post(body)[0], 400, body)
        self.assertEqual(self.post(b"", {"Content-Length": "-1"})[0], 400)
        self.assertEqual(self.post(b"", {"Content-Length": "x"})[0], 400)

    def test_a_huge_body_is_refused_unread(self):
        self.assertEqual(self.post(b"", {"Content-Length": "9999999999"})[0], 413)

    def test_a_model_failure_is_a_500_without_the_text(self):
        status, body = self.post(b'{"text": "BOOM my secret"}')
        self.assertEqual((status, body), (500, {"error": "translation failed"}))


if __name__ == "__main__":
    unittest.main()
