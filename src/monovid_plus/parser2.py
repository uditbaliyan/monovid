"""Annotation syntax v2 (backwards compatible with monovid v1).

v1 marks (kept):   a / b  line break      //  or blank line  paragraph      [topic]  (brackets stripped)
v2 marks (new):    {word=meaning}         vocabulary card for that word
                   @A:  /  @B:            speaker for this and following lines (until changed)
                   (pause 1.2)            intended pause, checked against the audio by the planner
                   #card Title text       forced title / key-line card (not spoken)
                   @style horror          switch style pack from here on (own line)
                   <<scene gas station at night>>   unspoken cue, applies from the next spoken word. `scene` sets that
                                          scene's image query; every other kind (<<sfx door>>, <<bed rain>> ...) is kept in
                                          meta["cues"] for later tools and ignored by alignment and captions
Aligners receive plain words only; extras live in side tables keyed by word index.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

from .text.script import ends_sentence, normalize

_VOCAB = re.compile(r"\{([^={}]+)=([^{}]*)\}")
_PAUSE = re.compile(r"\(\s*pause\s+([0-9.]+)\s*\)", re.I)
_CUE = re.compile(r"<<\s*([A-Za-z_][\w-]*)\s*([^<>]*?)\s*>>")
_SPEAKER = re.compile(r"^@([A-Za-z][\w ]{0,20}):\s*")
_STYLE = re.compile(r"^@style\s+([\w.-]+)\s*$", re.I)
_CARD = re.compile(r"^#card\s+(.+)$", re.I)
_LINE_SPLIT = re.compile(r"\s+/\s+|\s+/$|^/\s+")
_PARA_SPLIT = re.compile(r"\s*//+\s*")
_DANDA_SPLIT = re.compile(r"([\u0964\u0965])(?=[^\s\u0964\u0965\"')\]}\u201d\u2019])")   # आया।उसने -> two tokens
_ABBR = {"mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "vs.", "etc.", "e.g.", "i.e.", "no."}
_MARK = "\u27e6"


@dataclass
class Parsed:
    words: List[str] = field(default_factory=list)
    paragraph: List[int] = field(default_factory=list)
    line: List[int] = field(default_factory=list)
    sentence: List[int] = field(default_factory=list)
    speaker: List[str] = field(default_factory=list)
    vocab: Dict[int, str] = field(default_factory=dict)          # word index -> meaning
    pauses: Dict[int, float] = field(default_factory=dict)       # after word index -> seconds
    cards: List[dict] = field(default_factory=list)              # {index, text}
    style_switches: List[dict] = field(default_factory=list)     # {index, style}
    cues: List[dict] = field(default_factory=list)               # {index (next spoken word), kind, args}

    @property
    def clean_text(self) -> str:
        return " ".join(self.words)

    def meta(self) -> dict:
        return {"vocab": {str(k): v for k, v in self.vocab.items()},
                "pauses": {str(k): v for k, v in self.pauses.items()},
                "cards": self.cards, "style_switches": self.style_switches, "cues": self.cues}


def parse_script(text: str, digits: str = "keep") -> Parsed:
    """digits: keep | devanagari | western (applied to the whole script, after NFC normalisation)."""
    out = Parsed()
    text = normalize(text, digits)
    para, line_no, speaker, sent = -1, -1, "", 0
    new_sentence = True
    # blank lines are paragraph breaks too: turn them into // before splitting on lines
    text = re.sub(r"\n[ \t]*\n+", "\n//\n", text.strip().replace("\r\n", "\n"))
    pending_para = True
    for raw in text.split("\n"):
        raw = raw.strip()
        if not raw:
            continue
        m = _STYLE.match(raw)
        if m:
            out.style_switches.append({"index": len(out.words), "style": m.group(1)})
            continue
        m = _CARD.match(raw)
        if m:
            out.cards.append({"index": len(out.words), "text": m.group(1).strip()})
            continue
        m = _SPEAKER.match(raw)
        if m:
            speaker = m.group(1).strip()
            raw = raw[m.end():]
        for pi, chunk in enumerate(_PARA_SPLIT.split(raw)):
            if pi > 0:
                pending_para = True
            if not chunk.strip():
                continue
            for line in _LINE_SPLIT.split(chunk):
                if not line.strip():
                    continue
                vocab = []

                def keep_vocab(mm):
                    vocab.append(mm.group(2).strip())
                    return f" {_MARK}V{len(vocab) - 1}{_MARK}{mm.group(1).strip().replace(' ', chr(0xA0))} "
                line = _VOCAB.sub(keep_vocab, line)
                line = _PAUSE.sub(lambda mm: f" {_MARK}P{mm.group(1)}{_MARK} ", line)
                cue_list = []

                def keep_cue(mm):
                    cue_list.append((mm.group(1).lower(), mm.group(2).strip()))
                    return f" {_MARK}C{len(cue_list) - 1}{_MARK} "
                line = _CUE.sub(keep_cue, line)
                line = _DANDA_SPLIT.sub(r"\1 ", line)
                line = line.replace("[", " ").replace("]", " ")
                started = False
                for tok in line.split():
                    if tok.startswith(_MARK + "C"):
                        kind, args = cue_list[int(tok[2:-1])]
                        out.cues.append({"index": len(out.words), "kind": kind, "args": args})
                        continue
                    if tok.startswith(_MARK + "P"):
                        if out.words:
                            out.pauses[len(out.words) - 1] = float(tok[2:-1])
                        continue
                    vmean = None
                    if tok.startswith(_MARK + "V"):
                        end = tok.index(_MARK, 1)
                        vmean = vocab[int(tok[2:end])]
                        tok = tok[end + 1:]
                    first_part = True
                    for sub in tok.split("\xa0"):    # a vocab phrase may hold several words
                        if not sub:
                            continue
                        if not started:
                            started = True
                            line_no += 1
                            if pending_para:
                                para += 1
                                pending_para = False
                                new_sentence = True
                        if new_sentence:
                            sent += 1 if out.words else 0
                            new_sentence = False
                        if vmean is not None and first_part:
                            out.vocab[len(out.words)] = vmean
                        first_part = False
                        out.words.append(sub)
                        out.paragraph.append(max(para, 0))
                        out.line.append(max(line_no, 0))
                        out.sentence.append(sent)
                        out.speaker.append(speaker)
                        if ends_sentence(sub) and sub.lower() not in _ABBR:
                            new_sentence = True
    return out
