"""Surface shared ideas for review only when there is also distinctive textual evidence."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import ceil
from pathlib import Path

import numpy as np

from detector import Document, WORD, template_phrases

STOP = set("""a an the of in to as at on and or is it be by from that this with for
are was were has have had will can could would should not does do did their its
they them he she we you your our when which what how who then than there but
also after before during into over again through between within more each some first second same one two using used use example answer means model very other each such""".split())
MIN_SENTENCE_WORDS = 6


def split_passages(text):
    # Single line breaks often come from PDF line wrapping.
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n\s*\n", text) if s.strip()]


def answer_passages(item, template):
    doc = Document.parse(item["name"], item["text"], template)
    passages = []
    for start, end in doc.ranges:
        if start == end:
            continue
        stop = doc.spans[end][0] if end < len(doc.spans) else len(doc.text)
        segment = doc.text[doc.spans[start][0]:stop]
        passages.extend(s for s in split_passages(segment) if len(WORD.findall(s)) >= MIN_SENTENCE_WORDS)
    return list(dict.fromkeys(passages))


def terms(text):
    return [w for w in WORD.findall(text.casefold()) if w not in STOP]


@lru_cache(maxsize=1)
def load_sentence_model(path):
    from sentence_transformers import SentenceTransformer
    # Streamlit Community Cloud can fetch the small model on first startup.
    return SentenceTransformer(path, local_files_only=False)


@lru_cache(maxsize=1)
def swift_cache():
    return tempfile.TemporaryDirectory(prefix="assignment-swift-")


def embed(texts):
    """Load local models only. Student text never leaves the machine."""
    model_path = os.environ.get("ASSIGNMENT_SENTENCE_MODEL")
    if not model_path and sys.platform != "darwin":
        model_path = "sentence-transformers/paraphrase-MiniLM-L6-v2"
    if model_path:
        try:
            vectors = load_sentence_model(model_path).encode(texts, show_progress_bar=False)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            raise RuntimeError("Check the local Sentence Transformers installation and model folder.") from exc
        return vectors, "Sentence Transformers", 0.75

    swift = shutil.which("swift") if sys.platform == "darwin" else None
    if not swift:
        raise RuntimeError("Set up a local English sentence model using the README to enable this review.")
    helper = Path(__file__).with_name("english_vectors.swift")
    try:
        result = subprocess.run([swift, "-module-cache-path", swift_cache().name, str(helper)],
                                input=json.dumps([terms(t) for t in texts]), capture_output=True,
                                text=True, check=True, timeout=120)
        vectors = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError("English word vectors could not load. Check the Mac command-line tools or use the README’s local model option.") from exc
    return vectors, "macOS English word vectors", 0.77


def review_batch(batch, reference="", encoder=embed):
    docs = batch["documents"]
    template = template_phrases(batch.get("template", ""))
    passages = [answer_passages(doc, template) for doc in docs]
    reference = split_passages(reference)
    reference = [s for s in reference if terms(s)]
    review = {"pairs": {}, "engine": "", "checked": False}
    if len(docs) < 5 and not reference:
        review["message"] = "Add a reference answer or use at least five eligible submissions for class context."
        return review
    if sum(bool(p) for p in passages) < 2:
        review["message"] = "Too little comparable passage text after template exclusion."
        return review

    unique = list(dict.fromkeys(s for group in [*passages, reference] for s in group))
    index = {s: i for i, s in enumerate(unique)}
    vectors, engine, cutoff = encoder(unique)
    vectors = np.asarray(vectors, dtype=np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    ids = [np.array([index[s] for s in group], dtype=int) for group in passages]
    ref_ids = [index[s] for s in reference]
    vocab = [set(terms(s)) for s in unique]
    ref_terms = set().union(*(vocab[i] for i in ref_ids))
    # Count different submissions, so repeating one sentence within a file adds no votes.
    frequency = Counter()
    for doc in docs:
        parsed = Document.parse(doc["name"], doc["text"], template)
        frequency.update({w for segment in parsed.segments() for w in segment})
    rare = [{w for w in ws - ref_terms if (len(w) >= 3 or w.isdigit())
             and frequency[w] <= max(2, len(docs) // 8)} for ws in vocab]

    frequent = np.zeros(len(unique), dtype=bool)
    from_reference = np.zeros(len(unique), dtype=bool)
    for start in range(0, len(unique), 128):
        block = slice(start, start + 128)
        similarities = vectors[block] @ vectors.T
        votes = np.zeros(len(similarities), dtype=int)
        for group in ids:
            if len(group):
                votes += similarities[:, group].max(axis=1) >= cutoff
        frequent[block] = votes >= max(3, ceil(len(docs) * 0.3))
        if ref_ids:
            from_reference[block] = similarities[:, ref_ids].max(axis=1) >= cutoff

    common = frequent | from_reference
    review.update(engine=engine, checked=True,
                  reference_docs={i for i, group in enumerate(ids) if from_reference[group].any()},
                  common_docs={i for i, group in enumerate(ids) if frequent[group].any()})
    for left, right in combinations(range(len(docs)), 2):
        a, b = ids[left], ids[right]
        b = b[~common[b]]
        if not len(b):
            continue
        best = []
        for i in a[~common[a]]:
            scores = vectors[b] @ vectors[i]
            for pos in np.flatnonzero(scores >= cutoff):
                j = b[pos]
                # Exact repeats already have their own passage highlights.
                if WORD.findall(unique[i].casefold()) == WORD.findall(unique[j].casefold()):
                    continue
                anchors = rare[i] & rare[j]
                if len(anchors) < 2 or all(w.isdigit() for w in anchors):
                    continue
                if max(docs[left]["words"], docs[right]["words"]) < 25 and not any(w.isdigit() for w in anchors):
                    continue
                best.append((float(scores[pos]), unique[i], unique[j], sorted(anchors)))
            best = sorted(best, reverse=True)[:3]
        if best:
            review["pairs"][left, right] = best
    return review
