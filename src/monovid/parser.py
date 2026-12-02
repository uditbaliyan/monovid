"""Stage 2 of the pipeline: parse the annotated transcript.

Annotation syntax
-----------------
  /            line break (must be surrounded by whitespace:  "a / b")
  // or blank  paragraph break -> the visuals "change direction"
  [topic]      the topic of that line. Words inside the brackets are still
               spoken. Several brackets in one line split it into several
               topics (a topic runs until the next bracket).
  no brackets  the whole line is the topic.
  [Great Wall of China]  a multi-word bracket is one concept -> one image.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

_BRACKET = re.compile(r"\[([^\]]+)\]")
_PARA_SPLIT = re.compile(r"\s*//+\s*|\n\s*\n")
_LINE_SPLIT = re.compile(r"\s+/\s+|\s+/$|^/\s+")


@dataclass
class TopicSpan:
    query: str
    start_word: int  # inclusive index into ParsedScript.words
    end_word: int    # exclusive
    paragraph: int
    line: int


@dataclass
class ParsedScript:
    words: List[str] = field(default_factory=list)
    spans: List[TopicSpan] = field(default_factory=list)

    @property
    def clean_text(self) -> str:
        return " ".join(self.words)


def _query(text: str) -> str:
    q = re.sub(r"[^\w\s'-]", "", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", q).strip()


def _strip_stray(s: str) -> List[str]:
    return s.replace("[", "").replace("]", "").split()


def _parse_line(line: str, para: int, line_no: int, out: ParsedScript) -> bool:
    words = out.words
    line_start = len(words)
    boundaries = []  # (word index where topic's bracket starts, query)
    pos = 0
    for m in _BRACKET.finditer(line):
        words.extend(_strip_stray(line[pos:m.start()]))
        topic_words = _strip_stray(m.group(1))
        if topic_words:
            boundaries.append((len(words), _query(" ".join(topic_words))))
        words.extend(topic_words)
        pos = m.end()
    words.extend(_strip_stray(line[pos:]))
    line_end = len(words)
    if line_end == line_start:
        return False

    if not boundaries:
        q = _query(" ".join(words[line_start:line_end]))
        out.spans.append(TopicSpan(q, line_start, line_end, para, line_no))
        return True

    starts = [line_start] + [b[0] for b in boundaries[1:]]
    ends = starts[1:] + [line_end]
    for s, e, (_, q) in zip(starts, ends, boundaries):
        out.spans.append(TopicSpan(q, s, e, para, line_no))
    return True


def parse_script(text: str) -> ParsedScript:
    out = ParsedScript()
    para = -1
    line_no = 0
    for chunk in _PARA_SPLIT.split(text.strip()):
        if not chunk.strip():
            continue
        chunk = chunk.replace("\n", " ")
        made_any = False
        for line in _LINE_SPLIT.split(chunk):
            if line.strip():
                if not made_any:
                    para += 1
                    made_any = True
                if _parse_line(line, para, line_no, out):
                    line_no += 1
    return out
