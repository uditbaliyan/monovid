"""Shared data types and words.json / scene_plan.json I/O."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class WordTiming:
    index: int
    text: str                 # display text (keeps punctuation)
    start: float
    end: float
    speaker: str = ""
    paragraph: int = 0
    sentence: int = 0
    line: int = 0

    def to_json(self):
        return {"i": self.index, "t": self.text, "s": round(self.start, 3), "e": round(self.end, 3),
                "spk": self.speaker, "para": self.paragraph, "sent": self.sentence, "line": self.line}

    @staticmethod
    def from_json(d):
        return WordTiming(d["i"], d["t"], d["s"], d["e"], d.get("spk", ""), d.get("para", 0),
                          d.get("sent", 0), d.get("line", 0))


@dataclass
class WordsFile:
    words: List[WordTiming]
    duration: float
    audio: str = ""
    aligner: str = ""
    coverage: float = 1.0
    key: str = ""
    meta: Dict = field(default_factory=dict)   # vocab, pauses, cards, style_switches

    def save(self, path):
        Path(path).write_text(json.dumps({
            "version": 1, "audio": self.audio, "duration": self.duration, "aligner": self.aligner,
            "coverage": round(self.coverage, 4), "key": self.key, "meta": self.meta,
            "words": [w.to_json() for w in self.words]}, ensure_ascii=False, indent=1), encoding="utf-8")

    @staticmethod
    def load(path) -> "WordsFile":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return WordsFile([WordTiming.from_json(w) for w in d["words"]], d["duration"], d.get("audio", ""),
                         d.get("aligner", ""), d.get("coverage", 1.0), d.get("key", ""), d.get("meta", {}))


@dataclass
class Plan:
    """Editable scene plan. Self-contained: words are embedded, only audio is referenced."""
    style: str
    size: str
    fps: int
    duration: float
    audio: str
    words: List[WordTiming]
    scenes: List[dict]
    cards: List[dict] = field(default_factory=list)
    sentences: List[dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    meta: Dict = field(default_factory=dict)

    def save(self, path):
        Path(path).write_text(json.dumps({
            "version": 1, "style": self.style, "size": self.size, "fps": self.fps,
            "duration": round(self.duration, 3), "audio": self.audio, "scenes": self.scenes,
            "cards": self.cards, "sentences": self.sentences, "warnings": self.warnings, "meta": self.meta,
            "words": [w.to_json() for w in self.words]}, ensure_ascii=False, indent=1), encoding="utf-8")

    @staticmethod
    def load(path) -> "Plan":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return Plan(d["style"], d["size"], d["fps"], d["duration"], d.get("audio", ""),
                    [WordTiming.from_json(w) for w in d["words"]], d["scenes"], d.get("cards", []),
                    d.get("sentences", []), d.get("warnings", []), d.get("meta", {}))
