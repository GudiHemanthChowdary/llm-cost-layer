"""Token counting.

Every token number in the report comes from this file, so there is one place
to check when someone asks "how did you count that".

We count with tiktoken's o200k_base encoding, which is the tokenizer family the
GPT-6 models on our price sheet use. Two honest caveats, both in the README:

  * a provider's own tokenizer can differ by a few percent from tiktoken;
  * providers also add hidden template tokens that never appear in our text
    (the free endpoint we recorded from reported 253 prompt tokens for a
    5-token message). We count our own text only, so our figures are slightly
    conservative compared with what a provider would actually bill.
"""
import tiktoken

_ENCODINGS = {}


def encoding(name="o200k_base"):
    if name not in _ENCODINGS:
        _ENCODINGS[name] = tiktoken.get_encoding(name)
    return _ENCODINGS[name]


def count(text, enc="o200k_base"):
    """Token count of a string. Empty or None counts as zero."""
    if not text:
        return 0
    return len(encoding(enc).encode(text, disallowed_special=()))


def count_prompt(system, user, enc="o200k_base"):
    """Tokens in a chat request, text only (see the caveat in the module docstring)."""
    return count(system, enc) + count(user, enc)
