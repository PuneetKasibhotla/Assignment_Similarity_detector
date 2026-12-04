"""Rank submissions by vocabulary and find exact passages in their original text."""

import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import combinations
from math import log, sqrt
from pathlib import Path

from file_readers import SUPPORTED_FORMATS

MIN_DOCUMENT_WORDS = 10
MIN_PASSAGE_WORDS = 6
WORD = re.compile(r"[^\W_]+", flags=re.UNICODE)


def template_phrases(text):
    """Separate prompt blocks at blank lines; ignore case, punctuation and wrapping."""
    phrases = {}
    for block in re.split(r"\n\s*\n", text.strip()):
        words = [w.casefold() for w in WORD.findall(block)]
        if words:
            phrases.setdefault(words[0], []).append(words)
    return phrases


def answer_ranges(words, phrases):
    """Keep the contiguous ranges outside every occurrence of a prompt block."""
    start = 0
    for i, word in enumerate(words):
        for phrase in phrases.get(word, ()):
            end = i + len(phrase)
            if words[i:end] == phrase:
                if start < i:
                    yield start, i
                start = max(start, end)
    if start < len(words):
        yield start, len(words)


@dataclass
class Document:
    name: str
    text: str
    words: list[str]
    spans: list[tuple[int, int]]
    ranges: list[tuple[int, int]]
    note: str = ""

    @classmethod
    def parse(cls, name, text, phrases=None):
        matches = list(WORD.finditer(text))
        words = [m.group().casefold() for m in matches]
        ranges = list(answer_ranges(words, phrases)) if phrases else [(0, len(words))]
        return cls(name, text, words, [m.span() for m in matches], ranges)

    @property
    def answer_count(self):
        return sum(end - start for start, end in self.ranges)

    def segments(self):
        for start, end in self.ranges:
            yield self.words[start:end]



def ranked_pairs(documents):
    """Smoothed TF-IDF, with a common vocabulary across the entire batch."""
    answers = [[word for segment in doc.segments() for word in segment] for doc in documents]
    counts = [Counter(words) for words in answers]
    document_frequency = Counter()
    for count in counts:
        document_frequency.update(count.keys())

    weights = {word: 1 + log((1 + len(documents)) / (1 + frequency))
               for word, frequency in document_frequency.items()}
    vectors = []
    for count in counts:
        vector = {word: frequency * weights[word] for word, frequency in count.items()}
        norm = sqrt(sum(weight * weight for weight in vector.values()))
        vectors.append({word: weight / norm for word, weight in vector.items()})

    pairs = []
    for left, right in combinations(range(len(documents)), 2):
        a, b = vectors[left], vectors[right]
        if len(a) > len(b):
            a, b = b, a
        # The vectors already have length one, so their dot product is cosine.
        contributions = sorted(
            ((weight * b[word], word) for word, weight in a.items() if word in b),
            reverse=True,
        )
        score = sum(value for value, _ in contributions)
        identical = answers[left] == answers[right]
        pairs.append(dict(left=left, right=right,
                          score=1.0 if identical else round(min(score, 1.0), 12),
                          identical=identical,
                          shared_terms=[word for _, word in contributions[:8]]))
    return sorted(pairs, key=lambda pair: (-pair["score"], not pair["identical"]))


def windows(doc):
    for start, end in doc.ranges:
        for index in range(start, end - MIN_PASSAGE_WORDS + 1):
            yield index, tuple(doc.words[index:index + MIN_PASSAGE_WORDS])


def highlighted_parts(doc, shared):
    """Mark every word covered by a shared window, including repeated passages."""
    ranges = []
    for index, phrase in windows(doc):
        if phrase not in shared:
            continue
        end = index + MIN_PASSAGE_WORDS
        if ranges and index < ranges[-1][1]:
            ranges[-1][1] = end
        else:
            ranges.append([index, end])

    parts = []
    cursor = 0
    for first, end in ranges:
        start_char = doc.spans[first][0]
        end_char = doc.spans[end - 1][1]
        parts.extend([(False, doc.text[cursor:start_char]), (True, doc.text[start_char:end_char])])
        cursor = end_char
    parts.append((False, doc.text[cursor:]))
    return parts


def longest_run(left, right, shared):
    """Measure the longest qualifying run separately from merged highlights."""
    if not shared:
        return 0
    longest = 0
    for a in left.segments():
        for b in right.segments():
            if min(len(a), len(b)) <= longest:
                continue
            size = len(a) if a == b else SequenceMatcher(None, a, b, autojunk=False).find_longest_match().size
            longest = max(longest, size)
    return longest


def evidence(left, right):
    shared = {phrase for _, phrase in windows(left)}
    shared.intersection_update(phrase for _, phrase in windows(right))
    return dict(left=highlighted_parts(left, shared), right=highlighted_parts(right, shared),
                longest=longest_run(left, right, shared))


def analyze(files, template=""):
    phrases = template_phrases(template)
    documents, skipped = [], []
    for item in sorted(files, key=lambda item: item["name"].casefold()):
        name = item["name"]
        if Path(name).suffix.lower() not in SUPPORTED_FORMATS:
            reason = "Unsupported format"
        elif item.get("error"):
            reason = item["error"]
        else:
            doc = Document.parse(name, item["text"], phrases)
            if doc.answer_count >= MIN_DOCUMENT_WORDS:
                doc.note = item.get("note", "")
                documents.append(doc)
                continue
            if not doc.text.strip():
                reason = "Empty file"
            elif doc.answer_count < len(doc.words):
                reason = f"Insufficient answer after excluding template ({doc.answer_count} words)"
            else:
                reason = f"Insufficient text ({len(doc.words)} words)"
        skipped.append(dict(name=name, reason=reason))
    return dict(documents=[dict(name=doc.name, text=doc.text, words=doc.answer_count,
                                excluded=len(doc.words) - doc.answer_count, note=doc.note) for doc in documents],
                pairs=ranked_pairs(documents), skipped=skipped, passage_min=MIN_PASSAGE_WORDS,
                document_min=MIN_DOCUMENT_WORDS, template=template)
