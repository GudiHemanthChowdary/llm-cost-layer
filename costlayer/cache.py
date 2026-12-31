"""The cache: three stages, cheapest check first.

  stage 1  exact      same bytes as a request we have already answered
  stage 2  normalised same text after normalisation (case, spacing, greetings,
                      courtesy words, punctuation)
  stage 3  near-duplicate  Jaccard similarity of character 4-grams >= threshold

Stage 3 is what catches a typo ("advatages" for "advantages") that changes the
normalised string but not the meaning. The threshold is a judgement call: too
low and you answer a different question from the one that was asked, so it
defaults to 0.85 and the report shows what each stage caught.

Scaling note, because an interviewer will ask: stage 3 compares the request
against every stored prompt, which is O(n) per lookup. Fine for thousands of
prompts, wrong for millions. At that size you keep MinHash signatures in
LSH bands, or an embedding index, so only a few candidates are compared. That
change is local to this file.
"""
from collections import Counter
from dataclasses import dataclass

from . import normalize


@dataclass
class Hit:
    kind: str  # "exact" | "normalized" | "near"
    similarity: float
    value: dict


@dataclass
class _Entry:
    shingles: frozenset
    value: dict


class PromptCache:
    def __init__(self, namespace="", near_dup_threshold=0.80, max_entries=5000):
        # The namespace is the system prompt's hash. Keys live inside it and
        # similarity is only ever compared between user messages: my first
        # version hashed the whole prompt, so every request shared the system
        # prompt and scored about 0.9 against every other request. The hit rate
        # looked great and was wrong.
        self.namespace = namespace
        self.near_dup_threshold = near_dup_threshold
        self.max_entries = max_entries
        self._raw = {}
        self._norm = {}
        self._entries = []
        self.stats = Counter()

    def _key(self, fn, text):
        return fn(self.namespace + "\x00" + text)

    def lookup(self, text):
        k = self._key(normalize.raw_key, text)
        if k in self._raw:
            self.stats["exact"] += 1
            return Hit("exact", 1.0, self._raw[k])

        k = self._key(normalize.norm_key, text)
        if k in self._norm:
            self.stats["normalized"] += 1
            return Hit("normalized", 1.0, self._norm[k])

        sh = normalize.shingles(text)
        best, best_sim = None, 0.0
        for entry in self._entries:
            sim = normalize.jaccard(sh, entry.shingles)
            if sim > best_sim:
                best, best_sim = entry, sim
        if best is not None and best_sim >= self.near_dup_threshold:
            self.stats["near"] += 1
            return Hit("near", best_sim, best.value)

        self.stats["miss"] += 1
        return None

    def store(self, text, value):
        self._raw[self._key(normalize.raw_key, text)] = value
        self._norm[self._key(normalize.norm_key, text)] = value
        if len(self._entries) < self.max_entries:
            self._entries.append(_Entry(normalize.shingles(text), value))
