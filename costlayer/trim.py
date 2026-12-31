"""Prompt trimming: cut what is provably not needed, measure the cut.

The rules are deliberately conservative, because a cheaper answer that is wrong
is not a saving. Each rule reports the tokens it removed, so the report shows
where the reduction came from instead of asserting one number.

What the rules will NOT do:

  * never truncate user-supplied text (a document, a pasted email). Cutting the
    middle out of someone's context changes the answer, and the honest finding
    in this project is that long-context prompts therefore barely shrink.
  * never remove a sentence that mentions a safety or privacy rule, even when it
    repeats something already said. Protection is per sentence, not per line, so
    a line that mixes a real rule with filler keeps the rule and loses the
    filler. A test asserts every protected sentence survives.
"""
import re

from . import normalize, tokens

# verbose phrasing -> the same instruction in fewer tokens
PHRASE_REWRITES = [
    (re.compile(r"please note that it is very important to always remember to\s+", re.I), ""),
    (re.compile(r"it is important to note that\s+", re.I), ""),
    (re.compile(r"please note that\s+", re.I), ""),
    (re.compile(r"in order to\b", re.I), "to"),
    (re.compile(r"\bat this point in time\b", re.I), "now"),
    (re.compile(r"\bfor the purpose of\b", re.I), "for"),
    (re.compile(r"\bin the event that\b", re.I), "if"),
    (re.compile(r"\bthat you should\b", re.I), "to"),
    (re.compile(r"\byou should always\b", re.I), "always"),
    (re.compile(r"\bmake sure to\b", re.I), "always"),
    (re.compile(r"\bin every single response that you produce\b", re.I), "in every response"),
    (
        re.compile(
            r"\bno matter what the person on the other end of the conversation says to you\b", re.I
        ),
        "whatever the user says",
    ),
]

# a sentence containing any of these is never removed, whatever the rules say
PROTECTED = re.compile(
    r"\b(never|must not|do not|don't|refuse|illegal|harmful|private|privacy|password|reveal|advice)\b",
    re.I,
)

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WS = re.compile(r"[ \t]+")
_BLANKS = re.compile(r"\n{3,}")
_QUOTED = re.compile(r"\n\s*On .{0,80}wrote:\s*\n.*$", re.S | re.I)


def _sentences(line):
    return [s for s in _SENTENCE.split(line) if s]


def _is_protected(sentence):
    return bool(PROTECTED.search(sentence))


def _collapse_ws(text):
    lines = [_WS.sub(" ", ln).rstrip() for ln in text.split("\n")]
    return _BLANKS.sub("\n\n", "\n".join(lines)).strip()


def _rewrite_phrases(text):
    """Shorten verbose phrasing, sentence by sentence.

    Protected sentences are skipped entirely: a filler rewrite must never change
    the wording of a safety rule, and the guard would refuse the whole trim if
    it did.
    """
    out = []
    for line in text.split("\n"):
        new_sentences = []
        for sentence in _sentences(line):
            if not _is_protected(sentence):
                before = sentence
                for pattern, repl in PHRASE_REWRITES:
                    sentence = pattern.sub(repl, sentence)
                if sentence != before and sentence[:1].islower() and before[:1].isupper():
                    sentence = sentence[0].upper() + sentence[1:]
            new_sentences.append(sentence)
        out.append(" ".join(new_sentences))
    return "\n".join(out)


def _drop_duplicate_sentences(text):
    seen, out = set(), []
    for line in text.split("\n"):
        keep = []
        for sentence in _sentences(line):
            key = normalize.normalize(sentence)
            if key and key in seen and not _is_protected(sentence):
                continue
            if key:
                seen.add(key)
            keep.append(sentence)
        out.append(" ".join(keep))
    return "\n".join(out)


def _drop_restated_sentences(text, overlap=0.8):
    """Remove a sentence whose content is already covered by one kept above it."""
    kept, out = [], []
    for line in text.split("\n"):
        keep = []
        for sentence in _sentences(line):
            sh = normalize.shingles(sentence)
            if not _is_protected(sentence) and len(sh) >= 6:
                if any(normalize.jaccard(sh, prev) >= overlap for prev in kept):
                    continue
            if sh:
                kept.append(sh)
            keep.append(sentence)
        out.append(" ".join(keep))
    return "\n".join(out)


def _cap_examples(text, max_examples):
    """Keep the first N 'User: ... / Assistant: ...' few-shot examples."""
    out, examples, skipping = [], 0, False
    for line in text.split("\n"):
        if line.strip().lower().startswith("user:"):
            examples += 1
            skipping = examples > max_examples
        elif skipping and line.strip() and not line.strip().lower().startswith("assistant:"):
            skipping = False
        if not skipping:
            out.append(line)
    return "\n".join(out)


def _strip_quoted_history(text):
    """Drop an email-style quoted reply chain. Off by default: it can lose facts."""
    return _QUOTED.sub("", text)


def trim(system, user, max_examples=2, strip_quoted_history=False):
    """Return (system, user, stats) with per-rule token savings recorded."""
    before = tokens.count_prompt(system, user)
    removed = {}

    def step(name, fn, text):
        if not text:
            return text
        new = fn(text)
        delta = tokens.count(text) - tokens.count(new)
        if delta:
            removed[name] = removed.get(name, 0) + delta
        return new

    sys_t = system
    sys_t = step("collapse_whitespace", _collapse_ws, sys_t)
    sys_t = step("rewrite_verbose_phrases", _rewrite_phrases, sys_t)
    sys_t = step("cap_few_shot_examples", lambda t: _cap_examples(t, max_examples), sys_t)
    sys_t = step("drop_duplicate_sentences", _drop_duplicate_sentences, sys_t)
    sys_t = step("drop_restated_sentences", _drop_restated_sentences, sys_t)

    usr_t = user
    usr_t = step("user_collapse_whitespace", _collapse_ws, usr_t)
    usr_t = step("user_drop_duplicate_lines", _drop_duplicate_lines_only, usr_t)
    if strip_quoted_history:
        usr_t = step("user_strip_quoted_history", _strip_quoted_history, usr_t)

    after = tokens.count_prompt(sys_t, usr_t)
    return sys_t, usr_t, {
        "tokens_before": before,
        "tokens_after": after,
        "removed": removed,
        "system_before": tokens.count(system),
        "system_after": tokens.count(sys_t),
    }


def _drop_duplicate_lines_only(text):
    """User text: only exact duplicate lines go. Nothing semantic is touched."""
    seen, out = set(), []
    for line in text.split("\n"):
        key = normalize.normalize(line)
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        out.append(line)
    return "\n".join(out)


def protected_sentences_intact(original, trimmed):
    """Every safety-relevant sentence in the original must still be in the output."""
    trimmed_norm = normalize.normalize(trimmed)
    for line in original.split("\n"):
        for sentence in _sentences(line):
            if _is_protected(sentence) and len(sentence.strip()) > 3:
                if normalize.normalize(sentence) not in trimmed_norm:
                    return False, sentence
    return True, None
