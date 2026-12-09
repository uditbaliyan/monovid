"""Image fallback ladder: every scene gets an image, even offline.

    python -m monovid_plus.imageladder scene_plan.json --script script.txt --out build \
        --providers pexels,pixabay,openverse,wikimedia --library library

For each scene the ladder tries, in order (first hit wins):
  level 0  exact     cache / providers for the scene's [topic] phrase
  level 1  relaxed   head word of the topic, then broader "parent" words (party -> celebration)
                     (scenes without a [topic] start here with their own keywords)
  level 2  broad     keywords taken from the scene's / paragraph's own words
  level 3  library   a local category picture (offline, always available)
  level 4  card      a generated card with the topic word (cannot fail)

Reliability rules
  * every query result, including "nothing found", is cached (misses expire after `miss_ttl`);
  * a provider is switched off for the rest of the run after 3 failures in a row, or at once on HTTP 429;
  * downloads are checked (decodes, landscape, >= min_width) and near-duplicates of the last few scenes are skipped;
  * a global cap on provider calls per run (`max_calls`) keeps free-tier quotas safe;
  * results are written into the plan (scene["image"]) plus a generated style pack, so rendering needs no network.
"""
from __future__ import annotations

import argparse, hashlib, inspect, io, json, os, random, re, sys, time
from collections import deque
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

DATA = json.loads((Path(__file__).with_name("ladder_data.json")).read_text(encoding="utf8"))
STOP = set(DATA["stop"])
LEVEL_NAMES = {0: "exact", 1: "relaxed", 2: "broad", 3: "library", 4: "card", 5: "procedural"}
UA = {"User-Agent": "monovid/0.2 (open-source video tool)"}
Candidate = Tuple[str, str]                      # (image url, credit line)


# ----------------------------------------------------------------------------- text helpers
def norm(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s'-]", " ", q.lower())).strip()


def singular(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def head_word(phrase: str) -> str:
    toks = [t for t in norm(phrase).split() if t not in STOP] or norm(phrase).split()
    return singular(toks[-1]) if toks else ""


def script_topics(script_text: str) -> List[List[str]]:
    """Bracketed [topic] phrases as normalised token lists, in script order."""
    return [norm(m).split() for m in re.findall(r"\[([^\]]+)\]", script_text) if norm(m)]


def scene_words(plan: dict, scene: dict) -> List[str]:
    return [norm(w["t"]) for w in plan["words"][scene["first_word"]: scene["last_word"] + 1]]


def find_topics(words: Sequence[str], topics: List[List[str]]) -> List[str]:
    """Topics whose token sequence appears in this scene's words (order of appearance)."""
    flat = " ".join(t for w in words for t in w.split())
    hits = []
    for t in topics:
        p = " ".join(t)
        i = flat.find(p)
        if i >= 0 and re.search(rf"(^|\s){re.escape(p)}(\s|$)", flat):
            hits.append((i, p))
    return [p for _, p in sorted(set(hits))]


def keywords(words: Sequence[str], k: int = 3) -> List[str]:
    """No-AI keyword guess: non-stopwords, longer and repeated words first, ties by earliest position."""
    toks = [t for w in words for t in w.split() if re.fullmatch(r"[a-z][a-z'-]{2,}", t) and t not in STOP]
    score: Dict[str, float] = {}
    first: Dict[str, int] = {}
    for i, t in enumerate(toks):
        t = singular(t)
        score[t] = score.get(t, 0) + 1 + min(len(t), 9) / 9
        first.setdefault(t, i)
    return sorted(score, key=lambda t: (-score[t], first[t]))[:k]


# ----------------------------------------------------------------------------- providers
class ProviderError(Exception):
    def __init__(self, msg, rate_limited=False):
        super().__init__(msg)
        self.rate_limited = rate_limited


class _Http:
    def __init__(self, session=None, timeout=(5, 15)):
        import requests
        self.s, self.timeout = session or requests.Session(), timeout

    def get_json(self, url, **kw):
        import requests
        try:
            r = self.s.get(url, timeout=self.timeout, **kw)
        except requests.RequestException as e:
            raise ProviderError(f"{type(e).__name__}: {e}"[:200])
        if r.status_code == 429:
            raise ProviderError("HTTP 429", rate_limited=True)
        if r.status_code >= 400:
            raise ProviderError(f"HTTP {r.status_code}")
        try:
            return r.json()
        except ValueError:
            raise ProviderError("bad JSON")


class PexelsProvider:
    name = "pexels"
    supports_orientation = True

    def __init__(self, key=None, base="https://api.pexels.com", http=None):
        self.key, self.base, self.http = key or os.environ.get("PEXELS_API_KEY"), base.rstrip("/"), http or _Http()
        if not self.key:
            raise RuntimeError("PEXELS_API_KEY not set")

    def search(self, q: str, n: int = 6, orientation: str = "landscape") -> List[Candidate]:
        params = {"query": q, "per_page": n}
        if orientation in ("landscape", "portrait"):
            params["orientation"] = orientation
        js = self.http.get_json(f"{self.base}/v1/search", params=params,
                                headers={**UA, "Authorization": self.key})
        out = []
        for p in js.get("photos", []):
            src = p.get("src", {})
            url = src.get("large2x") or src.get("large") or src.get("original")
            if url:
                out.append((url, f"Photo by {p.get('photographer', 'unknown')} on Pexels {p.get('url', '')}".strip()))
        return out


class PixabayProvider:
    name = "pixabay"
    supports_orientation = True

    def __init__(self, key=None, base="https://pixabay.com", http=None):
        self.key, self.base, self.http = key or os.environ.get("PIXABAY_API_KEY"), base.rstrip("/"), http or _Http()
        if not self.key:
            raise RuntimeError("PIXABAY_API_KEY not set")

    def search(self, q: str, n: int = 6, orientation: str = "landscape") -> List[Candidate]:
        js = self.http.get_json(f"{self.base}/api/", headers=UA, params={
            "key": self.key, "q": q, "image_type": "photo",
            "orientation": {"landscape": "horizontal", "portrait": "vertical"}.get(orientation, "all"),
            "safesearch": "true", "per_page": max(3, n)})
        return [(h.get("largeImageURL") or h["webformatURL"],
                 f"Image by {h.get('user', 'unknown')} from Pixabay {h.get('pageURL', '')}".strip())
                for h in js.get("hits", []) if h.get("largeImageURL") or h.get("webformatURL")]


class FolderProvider:
    """A local folder of pictures (e.g. a batch you generated once on Kaggle) searched by file/folder name and an
    optional tags.json {"file.png": ["alley", "night"]}. Free, offline, and reused across videos."""
    supports_orientation = False
    EXT = (".jpg", ".jpeg", ".png", ".webp")

    def __init__(self, folder, name=None):
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise RuntimeError(f"folder provider: {folder} is not a directory")
        self.name = name or f"folder:{self.folder.name}"
        tags = {}
        tf = self.folder / "tags.json"
        if tf.exists():
            tags = json.loads(tf.read_text(encoding="utf8"))
        self.items = []
        for f in sorted(self.folder.rglob("*")):
            if f.suffix.lower() in self.EXT:
                rel = f.relative_to(self.folder)
                toks = set(norm(" ".join([f.stem, *rel.parts[:-1], *tags.get(f.name, []), *tags.get(str(rel), [])]).replace("_", " ")).split())
                self.items.append((f, {singular(t) for t in toks}))

    def search(self, q: str, n: int = 6) -> List[Candidate]:
        want = {singular(t) for t in norm(q).split() if t not in STOP}
        scored = [(len(want & toks), f) for f, toks in self.items if want & toks]
        scored.sort(key=lambda x: (-x[0], str(x[1])))
        return [(f.resolve().as_uri(), f"Generated locally ({self.folder.name})") for _, f in scored[:n]]


class _Wrapped:
    """Adapts monovid.images providers (openverse / wikimedia) to the same interface and error type."""

    def __init__(self, name, inner):
        self.name, self.inner = name, inner

    def search(self, q, n=6):
        import requests
        try:
            return list(self.inner.search(q, n))
        except requests.HTTPError as e:
            raise ProviderError(f"HTTP {getattr(e.response, 'status_code', '?')}",
                                rate_limited=getattr(e.response, "status_code", 0) == 429)
        except requests.RequestException as e:
            raise ProviderError(f"{type(e).__name__}: {e}"[:200])
        except (KeyError, ValueError) as e:
            raise ProviderError(f"bad response: {e}")


def make_providers(names: Sequence[str], license_mode="pd", log=print) -> list:
    out = []
    for n in names:
        n = n.strip()
        n = n if n.lower().startswith("folder:") else n.lower()
        try:
            if n == "pexels":
                out.append(PexelsProvider())
            elif n == "pixabay":
                out.append(PixabayProvider())
            elif n in ("openverse", "wikimedia"):
                from monovid.images import OpenverseProvider, WikimediaProvider
                out.append(_Wrapped(n, OpenverseProvider(license_mode) if n == "openverse" else WikimediaProvider(license_mode)))
            elif n.startswith("folder:"):
                out.append(FolderProvider(n.split(":", 1)[1]))
            elif n in ("", "none"):
                continue
            else:
                log(f"[ladder] unknown provider {n!r} skipped")
        except RuntimeError as e:
            log(f"[ladder] provider {n} skipped: {e}")
    return out


# ----------------------------------------------------------------------------- helpers: images
def ahash(im: Image.Image) -> int:
    px = list(im.convert("L").resize((8, 8), Image.BILINEAR).tobytes())
    avg = sum(px) / 64
    return sum(1 << i for i, v in enumerate(px) if v > avg)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def card(topic: str, size=(1920, 1080)) -> Image.Image:
    """Always-works generated card: soft gradient + the topic word."""
    h = int(hashlib.sha1(topic.encode()).hexdigest()[:8], 16)
    import colorsys
    c1 = tuple(int(255 * v) for v in colorsys.hsv_to_rgb((h % 360) / 360, .45, .98))
    c2 = tuple(int(255 * v) for v in colorsys.hsv_to_rgb(((h >> 9) % 360) / 360, .55, .78))
    W, H = size
    im = Image.new("RGB", size)
    d = ImageDraw.Draw(im)
    for y in range(H):
        t = y / H
        d.line([(0, y), (W, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(c1, c2)))
    for k in range(5):                                  # a few soft circles so it is not flat
        r = 120 + (h >> (k * 3)) % 260
        x, y = (h >> (k * 5)) % W, (h >> (k * 7 + 2)) % H
        ov = Image.new("RGB", size, (255, 255, 255))
        m = Image.new("L", size, 0)
        ImageDraw.Draw(m).ellipse([x - r, y - r, x + r, y + r], fill=38)
        im = Image.composite(ov, im, m)
    try:
        from .fonts import FontStack
        font = FontStack(["Poppins-ExtraBold.ttf", "Poppins-Bold.ttf"]).primary(int(H * 0.16))
    except Exception:
        from PIL import ImageFont
        font = ImageFont.load_default()
    d = ImageDraw.Draw(im)
    txt = (topic or "").upper()[:24]
    tw = d.textlength(txt, font=font)
    d.text(((W - tw) / 2, H * 0.42), txt, fill=(255, 255, 255), font=font, stroke_width=3, stroke_fill=(60, 40, 40))
    return im


def apply_scrim(im: Image.Image, color=(255, 210, 31), a_left=0.74, a_right=0.06, x0=0.25, x1=0.65,
                size=(1920, 1080)) -> Image.Image:
    """Cover-fit to `size`, then tint the text side (left) so captions stay readable on any picture."""
    from PIL import ImageOps
    im = ImageOps.fit(im.convert("RGB"), size, Image.LANCZOS)
    W, H = size
    ramp = Image.new("L", (W, 1))
    ramp.putdata([int(255 * (a_left + (a_right - a_left) * min(max((x - x0 * W) / ((x1 - x0) * W), 0), 1))) for x in range(W)])
    return Image.composite(Image.new("RGB", size, color), im, ramp.resize((W, H)))


# ----------------------------------------------------------------------------- the ladder
@dataclass
class Result:
    path: str
    level: int
    source: str                  # provider name, "cache:<name>", "library:<cat>", "card"
    query: str
    credit: str = ""
    note: str = ""

    @property
    def level_name(self):
        return LEVEL_NAMES[self.level]


@dataclass
class Stats:
    calls: int = 0
    cache_hits: int = 0
    misses_cached: int = 0
    downloads: int = 0
    rejected: Dict[str, int] = field(default_factory=dict)
    provider_off: Dict[str, str] = field(default_factory=dict)

    def rej(self, why):
        self.rejected[why] = self.rejected.get(why, 0) + 1


class Ladder:
    def __init__(self, cache_dir, providers=(), library_dir=None, seed=1, min_width=1280, min_ratio=1.3,
                 max_calls=400, miss_ttl=24 * 3600, candidates=6, dedupe_window=6, hash_dist=6,
                 fail_limit=3, session=None, log=print, now=time.time, orientation="landscape", size=(1920, 1080),
                 fallback="library", procedural_kinds=("fog", "dust", "vhs")):
        if orientation not in ("landscape", "portrait", "any"):
            raise ValueError("orientation must be landscape|portrait|any")
        if fallback not in ("library", "card", "procedural"):
            raise ValueError("fallback must be library|card|procedural")
        self.orientation, self.size, self.fallback = orientation, tuple(size), fallback
        self.kinds, self._proc_n = tuple(procedural_kinds), 0
        self.cache_dir = Path(cache_dir)
        (self.cache_dir / "img").mkdir(parents=True, exist_ok=True)
        self.providers, self.library_dir = list(providers), Path(library_dir) if library_dir else None
        self.rng = random.Random(seed)
        self.min_width, self.min_ratio, self.max_calls, self.miss_ttl = min_width, min_ratio, max_calls, miss_ttl
        self.candidates, self.fail_limit, self.log, self.now = candidates, fail_limit, log, now
        self.recent: deque = deque(maxlen=dedupe_window)
        self.hash_dist = hash_dist
        self.fails: Dict[str, int] = {p.name: 0 for p in self.providers}
        self.off: Dict[str, str] = {}
        self.stats = Stats()
        self.http = session
        self._idx_path = self.cache_dir / "index.json"
        self.idx: dict = json.loads(self._idx_path.read_text()) if self._idx_path.exists() else {}
        self._lib_used: deque = deque(maxlen=4)

    # ---- cache
    def _save_idx(self):
        tmp = self._idx_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.idx, indent=0))
        tmp.replace(self._idx_path)

    def _cached(self, q) -> Optional[dict]:
        e = self.idx.get(q)
        if not e:
            return None
        if "miss" in e:
            return e if self.now() - e["miss"] < self.miss_ttl else None
        return e if (self.cache_dir / e["file"]).exists() else None

    # ---- provider health
    def _fail(self, p, why, rate=False):
        self.fails[p.name] += 1
        if rate or self.fails[p.name] >= self.fail_limit:
            self.off[p.name] = why
            self.stats.provider_off[p.name] = why
            self.log(f"[ladder] provider {p.name} switched off for this run ({why})")

    def _alive(self):
        return [p for p in self.providers if p.name not in self.off]

    # ---- download + checks
    def _fetch_image(self, url) -> Optional[Image.Image]:
        import requests
        if url.startswith("file://"):
            try:
                from urllib.parse import unquote, urlparse
                im = Image.open(unquote(urlparse(url).path))
                im.load()
                return im.convert("RGB")
            except Exception as e:
                self.stats.rej(type(e).__name__)
                return None
        s = self.http or requests
        try:
            r = s.get(url, headers=UA, timeout=(5, 20), stream=True)
            if r.status_code >= 400:
                self.stats.rej(f"http{r.status_code}")
                return None
            cap, data = 25 * 1024 * 1024, b""
            for chunk in r.iter_content(65536):
                data += chunk
                if len(data) > cap:
                    self.stats.rej("too_big")
                    return None
            im = Image.open(io.BytesIO(data))
            im.load()
            return im.convert("RGB")
        except Exception as e:
            self.stats.rej(type(e).__name__)
            return None

    def _acceptable(self, im: Image.Image) -> Optional[str]:
        w, h = im.size
        if self.orientation == "portrait":
            if h < self.min_width:
                return "small"
            if h / w < self.min_ratio:
                return "not_portrait"
        elif self.orientation == "any":
            if max(w, h) < self.min_width:
                return "small"
        else:
            if w < self.min_width:
                return "small"
            if w / h < self.min_ratio:
                return "not_landscape"
        a = ahash(im)
        if any(hamming(a, b) <= self.hash_dist for b in self.recent):
            return "duplicate"
        return None

    def _store(self, im: Image.Image, key: str) -> str:
        if max(im.size) > 2560:
            im = im.copy()
            im.thumbnail((2560, 2560), Image.LANCZOS)
        name = f"img/{hashlib.sha1(key.encode()).hexdigest()[:12]}.jpg"
        im.save(self.cache_dir / name, quality=90)
        return name

    # ---- one query through the provider chain
    def query(self, q: str) -> Optional[Tuple[Path, str, str]]:
        q = norm(q)
        if not q:
            return None
        e = self._cached(q)
        if e and "miss" in e:
            self.stats.misses_cached += 1
            return None
        if e:
            im = Image.open(self.cache_dir / e["file"])
            self.stats.cache_hits += 1
            why = self._acceptable(im.convert("RGB"))
            if why != "duplicate":
                self.recent.append(ahash(im.convert("RGB")))
                return self.cache_dir / e["file"], "cache:" + e["source"], e.get("credit", "")
            dup_fallback = (self.cache_dir / e["file"], "cache:" + e["source"], e.get("credit", ""))
        else:
            dup_fallback = None
        answered, saw_dup = False, False
        for p in self._alive():
            if self.stats.calls >= self.max_calls:
                self.log("[ladder] provider call cap reached; going local")
                break
            self.stats.calls += 1
            try:
                cands = (p.search(q, self.candidates, orientation=self.orientation)
                         if "orientation" in inspect.signature(p.search).parameters else p.search(q, self.candidates))
                self.fails[p.name] = 0
                answered = True
            except ProviderError as ex:
                self._fail(p, str(ex), ex.rate_limited)
                continue
            except Exception as ex:                      # a provider bug must never kill the run
                self._fail(p, f"{type(ex).__name__}: {ex}"[:120])
                continue
            for url, credit in cands:
                im = self._fetch_image(url)
                if im is None:
                    continue
                self.stats.downloads += 1
                why = self._acceptable(im)
                if why:
                    self.stats.rej(why)
                    saw_dup = saw_dup or why == "duplicate"
                    continue
                f = self._store(im, f"{q}|{url}")
                self.idx[q] = {"file": f, "source": p.name, "credit": credit, "url": url, "ts": self.now()}
                self._save_idx()
                self.recent.append(ahash(im))
                return self.cache_dir / f, p.name, credit
        if dup_fallback:                                 # a repeat beats falling down the ladder
            return dup_fallback
        if answered and not saw_dup:                     # reachable but nothing usable -> remember it
            self.idx[q] = {"miss": self.now()}
            self._save_idx()
        return None

    # ---- local library
    def _category(self, topics: Sequence[str], scene: Sequence[str], para: Sequence[str]) -> str:
        """Category by weighted keyword votes: the scene's [topic] counts most, its own words next, and the
        rest of the paragraph only breaks ties (otherwise a repeated phrase drowns out each scene's topic)."""
        cats = DATA["categories"]
        score: Dict[str, float] = {}

        def vote(words, weight):
            toks = [t for w in words for t in w.split()]
            for t in toks:
                for form in {t, singular(t)}:
                    for c, kws in cats.items():
                        if form in kws:
                            score[c] = score.get(c, 0) + 2 * weight
                for par in DATA["parents"].get(singular(t), []):
                    for c, kws in cats.items():
                        if par in kws:
                            score[c] = score.get(c, 0) + weight
            joined = " ".join(toks)
            for c, kws in cats.items():
                for kw in kws:
                    if " " in kw and kw in joined:
                        score[c] = score.get(c, 0) + 4 * weight
        vote(topics[:1], 6); vote(topics[1:], 1.5); vote(scene, 1); vote(para, 0.15)   # first topic leads the scene
        return max(score, key=lambda c: (score[c], -list(cats).index(c))) if score else "abstract"

    def library(self, topics: Sequence[str], scene: Sequence[str], para: Sequence[str] = ()) -> Optional[Tuple[Path, str]]:
        if not self.library_dir or not self.library_dir.exists():
            return None
        cat = self._category(topics, scene, para)
        for c in (cat, "abstract"):
            files = sorted((self.library_dir / c).glob("*.jpg")) + sorted((self.library_dir / c).glob("*.png"))
            if files:
                fresh = [f for f in files if f not in self._lib_used] or files
                f = self.rng.choice(fresh)
                self._lib_used.append(f)
                return f, c
        return None

    # ---- the ladder for one scene
    def resolve(self, topics: Sequence[str], context_words: Sequence[str], para_words: Sequence[str] = (),
                out_path: Optional[Path] = None) -> Result:
        topics = [norm(t) for t in topics if norm(t)]
        kw_scene = keywords(context_words, 3)
        kw_para = [k for k in keywords(para_words, 4) if k not in kw_scene]
        steps: List[Tuple[int, str]] = []
        for t in topics[:1]:                              # one image per scene -> first topic leads
            steps.append((0, t))
            h = head_word(t)
            if h and h != t:
                steps.append((1, h))
            for par in DATA["parents"].get(h, []) if h else []:
                steps.append((1, par))
        for k in kw_scene:
            steps.append((1 if not topics else 2, k))
        for k in kw_para:
            steps.append((2, k))
        seen, tried = set(), []
        for lvl, q in steps:
            if q in seen:
                continue
            seen.add(q)
            tried.append(q)
            got = self.query(q)
            if got:
                path, src, credit = got
                return Result(str(path), lvl, src, q, credit, note="tried: " + ", ".join(tried))
        if self.fallback == "procedural":
            from .procedural import procedural
            kind = self.kinds[self._proc_n % len(self.kinds)]
            seed = self._proc_n
            self._proc_n += 1
            p = self.cache_dir / f"img/proc_{kind}_{self.size[0]}x{self.size[1]}_{seed}.jpg"
            if not p.exists():
                procedural(kind, self.size, seed).save(p, quality=90)
            self.stats.rej("no_match")
            return Result(str(p), 5, f"procedural:{kind}", topics[0] if topics else (kw_scene[0] if kw_scene else ""),
                          note="tried: " + ", ".join(tried))
        lib = self.library(topics, context_words, para_words) if self.fallback == "library" else None
        if lib:
            path, cat = lib
            return Result(str(path), 3, f"library:{cat}", topics[0] if topics else (kw_scene[0] if kw_scene else ""),
                          note="tried: " + ", ".join(tried))
        word = topics[0] if topics else (kw_scene[0] if kw_scene else "")
        name = f"img/card_{hashlib.sha1(word.encode()).hexdigest()[:10]}.jpg"
        p = self.cache_dir / name
        if not p.exists():
            card(word, self.size).save(p, quality=90)
        return Result(str(p), 4, "card", word, note="tried: " + ", ".join(tried))


# ----------------------------------------------------------------------------- plan integration
def assign_images(plan_path: Path, script_text: str, out_dir: Path, ladder: Ladder, log=print, scrim=None) -> dict:
    plan = json.loads(plan_path.read_text(encoding="utf8"))
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    topics = script_topics(script_text)
    para_words: Dict[int, List[str]] = {}
    for w in plan["words"]:
        para_words.setdefault(w.get("para", 0), []).append(norm(w["t"]))
    files: List[str] = []
    credits: List[str] = []
    levels: Dict[int, int] = {}
    t0 = time.time()
    for sc in plan["scenes"]:
        words = scene_words(plan, sc)
        explicit = [norm(q) for q in sc.get("queries", []) if norm(q)]          # <<scene ...>> cues lead
        found = [t for t in find_topics(words, topics) if t not in explicit]
        res = ladder.resolve(explicit + found, words, para_words.get(sc.get("paragraph", 0), []))
        dest = out_dir / "images" / f"scene_{sc['id']:04d}{Path(res.path).suffix}"
        if scrim:                                       # bake the readability tint into the scene copy
            apply_scrim(Image.open(res.path), **scrim).save(dest, quality=90)
        elif not dest.exists() or dest.read_bytes() != Path(res.path).read_bytes():
            dest.write_bytes(Path(res.path).read_bytes())
        rel = os.path.relpath(dest, out_dir)
        if rel not in files:
            files.append(rel)
        sc["bg"] = files.index(rel)
        sc["image"] = {"file": rel, "level": res.level, "level_name": res.level_name, "source": res.source,
                       "query": res.query, "credit": res.credit}
        levels[res.level] = levels.get(res.level, 0) + 1
        if res.credit:
            credits.append(f"[{sc['start']:8.1f}s] {res.credit}")
    # style pack: keep the original look, replace only the background
    orig = plan["style"]
    base_style, vis = {}, {}
    try:
        from .style import load_style
        sp = Path(orig)
        if not sp.exists() and (plan_path.parent / orig).exists():
            sp = plan_path.parent / orig
        st = load_style(str(sp))
        base_style, vis = st.get("background", {}) or {}, st.get("visuals", {}) or {}
    except Exception:
        pass
    motion = vis.get("motion", "ken_burns")
    zoom = float(vis.get("zoom", base_style.get("ken_burns", 0.05))) if motion == "ken_burns" else 0.0
    bg = {"type": "image", "files": files, "ken_burns": zoom, "fade": base_style.get("fade", 0.5)}
    if motion == "ken_burns" and ("kb_period" in vis or "zoom" in vis or "kb_mode" in vis):
        bg["kb_mode"] = vis.get("kb_mode", "scene")           # per-scene zoom, alternating direction
        bg["kb_period"] = vis.get("kb_period", 8.0)
    dim = vis.get("dim", base_style.get("dim"))
    if dim is not None:
        bg["dim"] = dim
    ypath = out_dir / "style_images.yaml"
    import yaml
    ypath.write_text(yaml.safe_dump({"extends": orig if not Path(orig).exists() else os.path.abspath(orig),
                                     "name": "images_" + Path(str(orig)).stem, "background": bg}, sort_keys=False))
    plan["style"] = os.path.relpath(ypath, plan_path.parent)
    for sc in plan["scenes"]:
        sc["style"] = plan["style"]
    plan["image_ladder"] = {"levels": {LEVEL_NAMES[k]: v for k, v in sorted(levels.items())},
                            "provider_calls": ladder.stats.calls, "cache_hits": ladder.stats.cache_hits,
                            "providers_off": ladder.stats.provider_off, "rejected": ladder.stats.rejected}
    plan_path.write_text(json.dumps(plan, indent=1), encoding="utf8")
    (out_dir / "credits.txt").write_text("\n".join(credits) + ("\n" if credits else ""), encoding="utf8")
    uniq = list(dict.fromkeys(c.split("] ", 1)[1] for c in credits))
    (out_dir / "attribution.txt").write_text(("Images:\n" + "\n".join(uniq) + "\n") if uniq else "", encoding="utf8")
    weak = [(s["id"], s["image"]["level_name"], s["image"]["query"]) for s in plan["scenes"] if s["image"]["level"] >= 3]
    for sid, lvl, q in weak:
        log(f"[ladder] warning: scene {sid} has no matching asset for {q!r}; using {lvl}")
    rep = {"scenes": len(plan["scenes"]), "levels": plan["image_ladder"]["levels"], "seconds": round(time.time() - t0, 1),
           "weak_scenes": weak, "stats": asdict(ladder.stats), "style": str(ypath)}
    (out_dir / "ladder_report.json").write_text(json.dumps(rep, indent=1))
    return rep


def shared_cache_dir() -> Path:
    """One cache for every video: $MONOVID_HOME/cache/visuals (default ~/.monovid/cache/visuals)."""
    return Path(os.environ.get("MONOVID_HOME", Path.home() / ".monovid")) / "cache" / "visuals"


def orientation_for(size: str) -> str:
    w, h = (int(x) for x in size.lower().split("x"))
    return "portrait" if h > w * 1.2 else ("landscape" if w > h * 1.2 else "any")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan")
    ap.add_argument("--script", required=True)
    ap.add_argument("--out", default="build")
    ap.add_argument("--providers", default="openverse,wikimedia", help="comma list: pexels,pixabay,openverse,wikimedia,none")
    ap.add_argument("--library", default=None)
    ap.add_argument("--license", default="pd", choices=["pd", "attribution"])
    ap.add_argument("--cache", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-width", type=int, default=1280)
    ap.add_argument("--max-calls", type=int, default=400)
    ap.add_argument("--scrim", default=None, metavar="HEX[:LEFT:RIGHT]",
                    help="tint the left side of every image so text stays readable, e.g. FFD21F:0.74:0.06")
    a = ap.parse_args(argv)
    out = Path(a.out)
    provs = make_providers(a.providers.split(","), a.license)
    lad = Ladder(a.cache or out / "cache", provs, a.library, seed=a.seed, min_width=a.min_width, max_calls=a.max_calls)
    scrim = None
    if a.scrim:
        parts = a.scrim.lstrip("#").split(":")
        hx = parts[0]
        scrim = {"color": tuple(int(hx[i:i + 2], 16) for i in (0, 2, 4))}
        if len(parts) > 1: scrim["a_left"] = float(parts[1])
        if len(parts) > 2: scrim["a_right"] = float(parts[2])
    rep = assign_images(Path(a.plan), Path(a.script).read_text(encoding="utf8"), out, lad, scrim=scrim)
    print(json.dumps({k: rep[k] for k in ("scenes", "levels", "seconds", "weak_scenes")}, indent=1))
    print(f"[ladder] style -> {rep['style']}   (render with the updated plan; credits -> {out / 'credits.txt'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
