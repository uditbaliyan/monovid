"""Ladder tests against a local mock of the Pexels / Pixabay APIs (no internet needed)."""
import io, json, threading, shutil
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import pytest
from PIL import Image, ImageDraw

from monovid_plus import imageladder as L
from monovid_plus.make_library import main as make_library


def jpg(w, h, seed=0):
    im = Image.new("RGB", (w, h), (30 + seed * 37 % 200, 90 + seed * 71 % 150, 60 + seed * 53 % 180))
    d = ImageDraw.Draw(im)
    for k in range(6 + seed):                              # different layout per seed -> different aHash
        x, y = (seed * 131 + k * 197) % w, (seed * 71 + k * 113) % h
        d.ellipse([x, y, x + w // 4, y + h // 3], fill=(255 - k * 30, 40 * k % 255, 200 if (k + seed) % 2 else 20))
    b = io.BytesIO(); im.save(b, "JPEG"); return b.getvalue()


class Mock(BaseHTTPRequestHandler):
    routes = {}            # query -> list of image keys
    mode = "ok"            # ok | 500 | 429
    hits = []
    images = {"good1": jpg(1600, 900, 1), "good2": jpg(1600, 900, 2), "good3": jpg(1600, 900, 3),
              "small": jpg(600, 340, 4), "portrait": jpg(1400, 2200, 5), "corrupt": b"not an image"}

    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        Mock.hits.append(u.path + ("?" + (q.get("query") or q.get("q") or [""])[0] if u.path != "/i" else ""))
        if u.path == "/i":                                   # image download
            key = q["k"][0]
            if key == "missing":
                return self._send(404, b"", "text/plain")
            return self._send(200, Mock.images[key], "image/jpeg")
        if Mock.mode == "500":
            return self._send(500, b"{}", "application/json")
        if Mock.mode == "429":
            return self._send(429, b"{}", "application/json")
        term = (q.get("query") or q.get("q") or [""])[0]
        keys = Mock.routes.get(term, [])
        base = f"http://127.0.0.1:{self.server.server_port}/i?k="
        if u.path == "/v1/search":
            assert self.headers.get("Authorization") == "KEY"
            body = {"photos": [{"src": {"large2x": base + k}, "photographer": "Ann", "url": "https://px/" + k} for k in keys]}
        else:
            body = {"hits": [{"largeImageURL": base + k, "user": "Bob", "pageURL": "https://pb/" + k} for k in keys]}
        self._send(200, json.dumps(body).encode(), "application/json")

    def _send(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)


@pytest.fixture()
def server():
    Mock.routes, Mock.mode, Mock.hits = {}, "ok", []
    s = HTTPServer(("127.0.0.1", 0), Mock); threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    p = tmp_path_factory.mktemp("lib") / "library"; make_library(p); return p


def ladder(tmp_path, base, lib=None, which=("pexels", "pixabay"), **kw):
    provs = []
    if "pexels" in which: provs.append(L.PexelsProvider("KEY", base))
    if "pixabay" in which: provs.append(L.PixabayProvider("KEY", base))
    return L.Ladder(tmp_path / "cache", provs, lib, log=lambda *_: None, **kw)


def calls():
    return [h for h in Mock.hits if not h.startswith("/i")]


def test_exact_hit_is_level0_and_cached(tmp_path, server):
    Mock.routes = {"break the ice": ["good1"]}
    r = ladder(tmp_path, server).resolve(["break the ice"], ["today", "phrase"])
    assert (r.level, r.source) == (0, "pexels") and "Pexels" in r.credit and Path(r.path).exists()
    n = len(calls())
    r2 = ladder(tmp_path, server).resolve(["break the ice"], ["today"])          # new instance, same cache dir
    assert r2.level == 0 and r2.source.startswith("cache:") and len(calls()) == n


def test_relaxation_head_word_then_parent(tmp_path, server):
    Mock.routes = {"ice": ["good1"]}
    r = ladder(tmp_path, server).resolve(["break the ice"], ["x"])
    assert (r.level, r.query) == (1, "ice")
    Mock.routes = {"celebration": ["good2"]}
    r = ladder(tmp_path / "b", server).resolve(["party"], ["x"])                 # party -> parent "celebration"
    assert (r.level, r.query) == (1, "celebration")


def test_scene_keywords_are_level2_when_topic_has_no_hit(tmp_path, server):
    Mock.routes = {"airport": ["good1"]}
    r = ladder(tmp_path, server).resolve(["zzzxqv"], ["we", "waited", "at", "the", "airport", "gate"])
    assert r.level == 2 and r.query == "airport"


def test_nothing_online_falls_to_library_with_right_category(tmp_path, server, lib):
    r = ladder(tmp_path, server, lib).resolve(["party"], ["imagine", "a", "party"])
    assert r.level == 3 and r.source == "library:celebration" and Path(r.path).exists()
    r = ladder(tmp_path / "c", server, lib).resolve(["zzzxqv"], ["nothing", "matches", "here"])
    assert r.source == "library:abstract"


def test_no_providers_no_library_gives_card(tmp_path):
    r = L.Ladder(tmp_path / "c", [], None, log=lambda *_: None).resolve(["frobnicate"], ["x"])
    assert r.level == 4 and Image.open(r.path).size == (1920, 1080)


def test_provider_circuit_breaker_after_3_failures(tmp_path, server, lib):
    Mock.mode = "500"
    lad = ladder(tmp_path, server, lib, which=("pexels",))
    for t in ("a1", "a2", "a3", "a4", "a5", "a6"):
        r = lad.resolve([t], ["x"])
        assert r.level >= 3                                                       # never raises, always an image
    assert "pexels" in lad.off and len([c for c in calls() if c.startswith("/v1")]) == 3   # stopped calling after 3


def test_429_switches_provider_off_immediately_and_next_provider_used(tmp_path, server):
    class Limited(L.PexelsProvider):
        def search(self, q, n=6): raise L.ProviderError("HTTP 429", rate_limited=True)
    Mock.routes = {"coffee": ["good1"]}
    lad = L.Ladder(tmp_path / "c", [Limited("KEY", server), L.PixabayProvider("KEY", server)], None, log=lambda *_: None)
    r = lad.resolve(["coffee"], ["x"])
    assert r.source == "pixabay" and "pexels" in lad.off and lad.stats.provider_off["pexels"] == "HTTP 429"


def test_bad_images_are_skipped_good_one_used(tmp_path, server):
    Mock.routes = {"city": ["missing", "corrupt", "small", "portrait", "good1"]}
    lad = ladder(tmp_path, server)
    r = lad.resolve(["city"], ["x"])
    assert r.level == 0 and Image.open(r.path).size[0] >= 1280
    assert {"http404", "UnidentifiedImageError", "small", "not_landscape"} <= set(lad.stats.rejected)


def test_all_candidates_bad_goes_down_the_ladder_and_miss_is_cached(tmp_path, server, lib):
    Mock.routes = {"city": ["small", "corrupt"]}
    lad = ladder(tmp_path, server, lib, which=("pexels",))
    assert lad.resolve(["city"], ["x"]).level == 3
    n = len(calls())
    assert ladder(tmp_path, server, lib, which=("pexels",)).resolve(["city"], ["x"]).level == 3
    assert len(calls()) == n                                                      # cached miss: no new API calls


def test_duplicate_images_are_not_used_for_neighbouring_scenes(tmp_path, server):
    Mock.routes = {"one": ["good1", "good2"], "two": ["good1", "good3"]}
    lad = ladder(tmp_path, server)
    a, b = lad.resolve(["one"], ["x"]), lad.resolve(["two"], ["x"])
    assert Path(a.path) != Path(b.path) and "duplicate" in lad.stats.rejected


def test_call_cap(tmp_path, server, lib):
    lad = ladder(tmp_path, server, lib, which=("pexels",), max_calls=2)
    for t in ("a", "b", "c", "d"):
        assert lad.resolve([t], ["x"]).level >= 3
    assert len([c for c in calls() if c.startswith("/v1")]) == 2


def test_provider_exception_never_kills_run(tmp_path, lib):
    class Boom:
        name = "boom"
        def search(self, q, n=6): raise ValueError("surprise")
    r = L.Ladder(tmp_path / "c", [Boom()], lib, log=lambda *_: None).resolve(["party"], ["x"])
    assert r.level == 3


def test_text_helpers():
    assert L.head_word("break the ice") == "ice" and L.head_word("parties") == "party"
    words = ["imagine", "you", "are", "at", "a", "party", "and", "you", "do", "not", "know", "anyone"]
    assert L.find_topics(words, [["party"], ["job"]]) == ["party"]
    assert L.keywords(["we", "visited", "the", "airport", "airport", "terminal"], 2)[0] == "airport"
    assert L.script_topics("Go to a [new job] and [party]!") == [["new", "job"], ["party"]]


def test_end_to_end_plan_assignment(tmp_path, server, lib):
    demo = Path(__file__).resolve().parents[2] / "demo"
    if not (demo / "scene_plan.json").exists():
        pytest.skip("demo plan not present")
    work = tmp_path / "w"; work.mkdir()
    shutil.copy(demo / "scene_plan.json", work / "scene_plan.json")
    Mock.routes = {"break the ice": ["good1"]}
    rep = L.assign_images(work / "scene_plan.json", (demo / "lesson.txt").read_text(), work / "build",
                          ladder(tmp_path, server, lib))
    plan = json.loads((work / "scene_plan.json").read_text())
    assert all("image" in s and Path(work / "build" / s["image"]["file"]).exists() for s in plan["scenes"])
    assert plan["scenes"][0]["image"]["level"] == 0 and sum(rep["levels"].values()) == len(plan["scenes"])
    assert (work / "build" / "style_images.yaml").exists() and (work / "build" / "credits.txt").read_text().strip()


def test_library_category_follows_scene_topic_not_paragraph_context(tmp_path, lib):
    """Regression: a paragraph that mentions 'break the ice' must not turn every scene into 'cold'."""
    lad = L.Ladder(tmp_path / "c", [], lib, log=lambda *_: None)
    para = ["today", "phrase", "is", "break", "the", "ice", "it", "means", "to", "start", "a", "conversation", "party"]
    assert lad.resolve(["party"], ["imagine", "a", "party"], para).source == "library:celebration"
    assert lad.resolve(["job"], ["a", "new", "job"], para).source == "library:work"
    assert lad.resolve(["break the ice"], ["break", "the", "ice"], para).source == "library:cold"
    assert lad.resolve([], ["we", "ate", "lunch"], para).source == "library:food"


def test_first_topic_leads_when_scene_has_two_topics(tmp_path, lib):
    lad = L.Ladder(tmp_path / "c", [], lib, log=lambda *_: None)
    r = lad.resolve(["job", "break the ice"], ["a", "small", "joke", "can", "break", "the", "ice"], [])
    assert r.source == "library:work"


def test_scrim_tints_left_more_than_right_and_sets_size():
    base = Image.new("RGB", (2400, 1200), (0, 0, 0))
    out = L.apply_scrim(base, color=(255, 210, 31), a_left=0.8, a_right=0.1)
    assert out.size == (1920, 1080)
    assert out.getpixel((10, 500))[0] > 180          # left: strongly yellow
    assert out.getpixel((1900, 500))[0] < 60         # right: almost untouched (black stays dark)
