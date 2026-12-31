"""Routing: score how hard a request looks, then pick a tier.

This is the part of the project with the most hand-waving in it, and the README
says so. The score is a weighted sum of things you can read off the text, not a
trained model, because with a few dozen labelled examples a trained model would
just memorise the examples and I could not defend the weights in an interview.

Features, and why each one is there:

  length        long instructions usually carry more constraints (scored on the
                instruction, not on any document pasted after it)
  arithmetic    digits plus words like "each", "percent", "remaining": word
                problems are the classic case where a small model goes wrong
  multi_part    two or more questions, or "then"/"also": several answers to get right
  reasoning     "why", "compare", "step by step", "trade-off"
  code          a code block or a debugging request
  formatting    "exactly", "in the format", "bullet", "table": easy to get wrong
  long_context  a big pasted context: grounding is harder even if the question is easy
  extract       "summarise", "extract", "classify", "list", "identify": the answer
                is in the text, so the cheap model is usually fine

The negative weight on extract is what keeps long summarisation requests on the
cheap tier instead of routing them up just for being long. That interaction is
the single most useful thing the labels taught me.
"""
import math
import re

from . import tokens

FEATURE_WEIGHTS = {
    "length": 0.12,
    "arithmetic": 0.70,
    "multi_part": 0.10,
    "reasoning": 0.12,
    "code": 0.15,
    "formatting": 0.10,
    "long_context": 0.04,
    "extract": -0.30,
}

_ARITH_WORDS = re.compile(
    r"\b(how many|how much|total|each|per|percent|percentage|remaining|left|"
    r"times as many|twice|half|third|quarter|sum|difference|cost|price|discount)\b",
    re.I,
)
_REASON_WORDS = re.compile(r"\b(why|explain|compare|step by step|prove|derive|trade-?off|implications)\b", re.I)
_FORMAT_WORDS = re.compile(r"\b(exactly|in the format|bulleted|bullets|table|each one|for every|as a list)\b", re.I)
_EXTRACT_WORDS = re.compile(r"\b(summari[sz]e|summary|extract|classify|identify|list|which of|tell me whether|points?)\b", re.I)
_CODE = re.compile(r"```|\bdef \b|\bdebug\b|\btraceback\b|\berror:\b")

# Where a pasted document starts. Difficulty lives in the instruction, not in the
# size of the document attached to it, so length and context features are scored
# on the instruction alone. This one change was worth 7 points of accuracy.
_PAYLOAD = re.compile(r"\n\s*(context|document|reference text|passage|article):\s*\n", re.I)


def instruction_part(text):
    m = _PAYLOAD.search(text)
    return text[: m.start()] if m else text


def features(text):
    instruction = instruction_part(text)
    n = tokens.count(instruction)
    digits = len(re.findall(r"\d", instruction))
    ops = len(re.findall(r"[+\-*/=%$]", instruction))
    questions = instruction.count("?")
    parts = len(re.findall(r"\b(and then|also|additionally|then|secondly)\b", instruction, re.I))
    words = len(re.findall(r"\w+", instruction))

    f = {}
    f["length"] = min(1.0, math.log1p(n) / math.log1p(500))
    # arithmetic needs a cue word as well as digits, so a date in a history
    # question does not look like a word problem on its own
    if _ARITH_WORDS.search(instruction):
        f["arithmetic"] = min(1.0, 0.60 + 0.40 * min(1.0, (digits + 3 * ops) / 20.0))
    else:
        f["arithmetic"] = 0.0
    f["multi_part"] = min(1.0, (max(0, questions - 1) + parts) / 3.0)
    f["reasoning"] = 1.0 if _REASON_WORDS.search(instruction) else 0.0
    f["code"] = 1.0 if _CODE.search(instruction) else 0.0
    f["formatting"] = 1.0 if _FORMAT_WORDS.search(instruction) else 0.0
    # a big pasted document is a small extra signal: grounding gets harder
    f["long_context"] = min(1.0, max(0, tokens.count(text) - 400) / 1200.0)
    f["extract"] = 1.0 if _EXTRACT_WORDS.search(instruction) else 0.0
    f["_words"] = words
    return f


def score(text):
    """Return (score in 0..1, contributions sorted by size)."""
    f = features(text)
    contrib = {k: FEATURE_WEIGHTS[k] * v for k, v in f.items() if k in FEATURE_WEIGHTS}
    total = sum(contrib.values())
    return max(0.0, min(1.0, total)), contrib


def route(text, threshold=0.5):
    s, _ = score(text)
    return ("expensive" if s >= threshold else "cheap"), s


def explain(text, threshold=0.5):
    s, contrib = score(text)
    top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:4]
    bits = ", ".join(f"{k} {v:+.2f}" for k, v in top)
    return f"score {s:.2f} -> {'expensive' if s >= threshold else 'cheap'} ({bits})"
