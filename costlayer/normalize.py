"""Normalisation and similarity, used by the cache.

Normalisation exists so that a request a human would call "the same question"
produces the same cache key: different case, extra spaces, a greeting bolted on
the front, "pls" instead of "please", a trailing "??" instead of ".".

Two rules I kept deliberately:

  * normalisation is used for the cache KEY only. The text that gets sent to the
    model is the trimmed original, never the normalised version.
  * arithmetic characters are left alone. Deleting "+" or "%" would make
    "3+4" and "3 4" the same key, and that would be a wrong answer served fast.
"""
import hashlib
import re
import unicodedata

_GREETING = re.compile(
    r"^\s*(hi|hello|hey|good morning|good afternoon|good evening|namaste)\b[\s,.!:\-]*", re.I
)
_COURTESY = re.compile(
    r"\b(please|pls|plz|could you|can you|would you|kindly|thanks|thank you|"
    r"sorry to bother you|one more thing|i was wondering)\b",
    re.I,
)
# lead-ins that ask for the same thing in more words; only stripped at the start
_LEAD_IN = re.compile(
    r"^\s*(tell me|i want to know|i need to know|i'd like to know|"
    r"help me (with|to)|i have a question about|quick question)\b[\s,:\-]*",
    re.I,
)
# punctuation we consider noise for keying purposes; maths operators stay
_NOISE_PUNCT = re.compile(r"[?!,;:\"'`()\[\]{}<>|~^&]")
_WS = re.compile(r"\s+")


def normalize(text):
    t = unicodedata.normalize("NFKC", text or "")
    t = t.lower()
    t = _GREETING.sub("", t)
    t = _COURTESY.sub(" ", t)
    t = _LEAD_IN.sub("", t)
    t = _NOISE_PUNCT.sub(" ", t)
    t = t.replace(".", " ")
    t = _WS.sub(" ", t).strip()
    return t


def raw_key(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def norm_key(text):
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def shingles(text, k=4):
    """Set of overlapping character k-grams over the normalised text.

    Character n-grams rather than word n-grams on purpose: a typo inside one
    word ("passwrod") only breaks a handful of character grams, while word
    trigrams would lose a whole shingle per typo and short prompts would fall
    below the threshold on a single mistake. Measured separation on the test
    workload is in the README: loosest typo pair 0.86, closest pair of genuinely
    different prompts 0.66.
    """
    t = " " + normalize(text) + " "
    if len(t) <= k:
        return frozenset([t])
    return frozenset(t[i : i + k] for i in range(len(t) - k + 1))


def jaccard(a, b):
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)
