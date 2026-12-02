"""Stage 1: find one image per topic.

Copyright-free providers (no API key needed):
  openverse   - Openverse, aggregated openly-licensed images
  wikimedia   - Wikimedia Commons
Others: pexels (key; free licence), google (key; NOT licence-filtered), none (placeholders).

License modes (openverse / wikimedia):
  pd           CC0 / public domain only -> no attribution needed (default)
  attribution  also CC BY / CC BY-SA -> credit lines are written to <output>_credits.txt

Providers return [(image_url, credit_line)].
"""
from __future__ import annotations

import hashlib
import io
import os
import random
import re
from pathlib import Path
from typing import List, Optional, Protocol, Tuple

import requests
from PIL import Image, ImageDraw

from .fonts import load_font

UA = {"User-Agent": "monovid/0.1 (https://example.invalid; open-licence slideshow tool)"}
Candidate = Tuple[str, str]


class ImageProvider(Protocol):
    def search(self, query: str, n: int) -> List[Candidate]: ...


class OpenverseProvider:
    def __init__(self, license_mode: str = "pd", token: Optional[str] = None):
        self.licenses = "cc0,pdm" if license_mode == "pd" else "cc0,pdm,by,by-sa"
        token = token or os.environ.get("OPENVERSE_TOKEN")  # optional, raises rate limits
        self.headers = {**UA, **({"Authorization": f"Bearer {token}"} if token else {})}

    def search(self, query: str, n: int = 5) -> List[Candidate]:
        r = requests.get("https://api.openverse.org/v1/images/", headers=self.headers, timeout=20,
                         params={"q": query, "license": self.licenses, "page_size": n,
                                 "mature": "false", "extension": "jpg,png"})
        r.raise_for_status()
        out = []
        for it in r.json().get("results", []):
            lic = f"{it.get('license', '').upper()} {it.get('license_version') or ''}".strip()
            credit = f"\"{it.get('title') or query}\" by {it.get('creator') or 'unknown'} ({lic}) {it.get('foreign_landing_url') or ''}"
            out.append((it["url"], credit.strip()))
        return out


def _wikimedia_ok(license_name: str, mode: str) -> bool:
    l = license_name.lower()
    if l.startswith(("cc0", "public domain", "pd")):
        return True
    return mode == "attribution" and re.match(r"cc by(-sa)?( |$)", l) is not None


def _strip_html(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s or "").strip()


class WikimediaProvider:
    def __init__(self, license_mode: str = "pd"):
        self.mode = license_mode

    def search(self, query: str, n: int = 5) -> List[Candidate]:
        r = requests.get("https://commons.wikimedia.org/w/api.php", headers=UA, timeout=20, params={
            "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
            "gsrsearch": f"{query} filetype:bitmap", "gsrlimit": n * 4, "prop": "imageinfo",
            "iiprop": "url|extmetadata|mime", "iiurlwidth": 1280})
        r.raise_for_status()
        pages = sorted(r.json().get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
        out = []
        for pg in pages:
            info = (pg.get("imageinfo") or [{}])[0]
            meta = info.get("extmetadata", {})
            lic = meta.get("LicenseShortName", {}).get("value", "")
            if info.get("mime") not in ("image/jpeg", "image/png") or not _wikimedia_ok(lic, self.mode):
                continue
            artist = _strip_html(meta.get("Artist", {}).get("value", "")) or "unknown"
            out.append((info.get("thumburl") or info["url"],
                        f"\"{pg['title']}\" by {artist} ({lic}) {info.get('descriptionurl', '')}"))
            if len(out) >= n:
                break
        return out


class PexelsProvider:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("PEXELS_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set PEXELS_API_KEY for the pexels provider.")

    def search(self, query: str, n: int = 5) -> List[Candidate]:
        r = requests.get("https://api.pexels.com/v1/search", params={"query": query, "per_page": n},
                         headers={"Authorization": self.api_key}, timeout=20)
        r.raise_for_status()
        return [(p["src"]["large"], f"Photo by {p['photographer']} on Pexels {p['url']}")
                for p in r.json().get("photos", [])]


class GoogleProvider:
    """Not licence-filtered: results are usually copyrighted."""

    def __init__(self, api_key: Optional[str] = None, cse_id: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        self.cse_id = cse_id or os.environ.get("GOOGLE_CSE_ID")
        if not (self.api_key and self.cse_id):
            raise RuntimeError("Set GOOGLE_API_KEY and GOOGLE_CSE_ID for the google provider.")

    def search(self, query: str, n: int = 5) -> List[Candidate]:
        r = requests.get("https://www.googleapis.com/customsearch/v1", timeout=20, params={
            "key": self.api_key, "cx": self.cse_id, "q": query, "searchType": "image",
            "num": min(n, 10), "safe": "active"})
        r.raise_for_status()
        return [(it["link"], it.get("image", {}).get("contextLink", "")) for it in r.json().get("items", [])]


def make_provider(name: Optional[str], license_mode: str = "pd") -> Optional[ImageProvider]:
    if name in (None, "none"):
        return None
    return {"openverse": lambda: OpenverseProvider(license_mode),
            "wikimedia": lambda: WikimediaProvider(license_mode),
            "pexels": PexelsProvider, "google": GoogleProvider}[name]()


def placeholder(query: str, size=(1024, 640)) -> Image.Image:
    h = int(hashlib.sha1(query.encode()).hexdigest()[:6], 16)
    im = Image.new("RGB", size, (60 + h % 120, 60 + (h >> 8) % 120, 60 + (h >> 16) % 120))
    d = ImageDraw.Draw(im)
    font = load_font(56)
    text = query or "?"
    d.text(((size[0] - d.textlength(text, font=font)) / 2, size[1] / 2 - 30), text, fill=(255, 255, 255), font=font)
    return im


class ImageFetcher:
    """Collect top-N results for a topic, save one random pick to disk (cached)."""

    def __init__(self, provider: Optional[ImageProvider], cache_dir: Path, top_n: int = 5,
                 seed: Optional[int] = None):
        self.provider, self.top_n = provider, top_n
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(seed)
        self.credits: dict = {}

    def _path(self, query: str) -> Path:
        return self.cache_dir / (hashlib.sha1(query.lower().encode()).hexdigest()[:16] + ".jpg")

    def fetch(self, query: str) -> Path:
        path = self._path(query)
        credit_file = path.with_suffix(".credit")
        if path.exists():
            if credit_file.exists():
                self.credits[query] = credit_file.read_text(encoding="utf-8")
            return path
        if self.provider is not None:
            try:
                cands = list(self.provider.search(query, self.top_n))
            except Exception as e:
                print(f"[monovid] search failed for {query!r}: {e}")
                cands = []
            self.rng.shuffle(cands)
            for url, credit in cands:
                try:
                    resp = requests.get(url, headers=UA, timeout=30)
                    resp.raise_for_status()
                    Image.open(io.BytesIO(resp.content)).convert("RGB").save(path, "JPEG", quality=92)
                    self.credits[query] = credit
                    credit_file.write_text(credit, encoding="utf-8")
                    return path
                except Exception:
                    continue
            print(f"[monovid] no usable image for {query!r}; using placeholder")
        placeholder(query).save(path, "JPEG", quality=92)
        return path
