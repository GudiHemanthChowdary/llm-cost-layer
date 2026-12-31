"""Build the test workload from real public prompt sets.

Two public sources, fetched once and then committed as plain JSONL so the rest
of the project runs offline:

  * databricks/databricks-dolly-15k - 15k human-written instruction/response
    pairs, labelled by category. We take short requests across six categories
    plus summarisation requests, which carry a real document as context and so
    give us genuinely long prompts.
  * openai/gsm8k - grade-school maths word problems, used as the "hard,
    multi-step reasoning" half of the workload.

Run:  python scripts/sample_prompts.py
Writes: data/prompts.jsonl, data/requests.jsonl
"""
import json
import random
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEED = 20261231

DOLLY = "databricks/databricks-dolly-15k"
GSM8K = "openai/gsm8k"


def fetch_rows(dataset, config, split, offsets, length=100):
    rows = []
    for off in offsets:
        q = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": off, "length": length}
        )
        req = urllib.request.Request(
            "https://datasets-server.huggingface.co/rows?" + q,
            headers={"User-Agent": "curl/8"},
        )
        payload = json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
        rows.extend(r["row"] for r in payload["rows"])
    return rows


def build_dolly_prompts(rows, rng):
    """Pick short requests per category, plus long summarisation requests."""
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    want_short = {
        "open_qa": 6,
        "general_qa": 6,
        "closed_qa": 8,
        "brainstorming": 5,
        "classification": 5,
        "information_extraction": 4,
        "creative_writing": 4,
    }
    picked = []
    for cat, n in want_short.items():
        pool = by_cat.get(cat, [])
        for r in rng.sample(pool, min(n, len(pool))):
            text = r["instruction"].strip()
            if r.get("context"):
                text = f"{text}\n\nContext:\n{r['context'].strip()}"
            picked.append(
                {"source": f"dolly:{cat}", "difficulty_hint": None, "text": text}
            )

    # Summarisation rows carry a real document, so they give long prompts.
    summ = [r for r in by_cat.get("summarization", []) if r.get("context")]
    for r in rng.sample(summ, 12):
        text = f"{r['instruction'].strip()}\n\nDocument:\n{r['context'].strip()}"
        picked.append({"source": "dolly:summarization", "difficulty_hint": None, "text": text})
    return picked


def build_gsm8k_prompts(rows, rng, n=18):
    out = []
    for r in rng.sample(rows, n):
        out.append(
            {
                "source": "gsm8k:math",
                "difficulty_hint": None,
                "text": r["question"].strip(),
            }
        )
    return out


# --- near-duplicate traffic -------------------------------------------------
# A random sample of real prompts contains almost no repeats, but real traffic
# is full of them: people retype the same question with a typo, in lower case,
# with a greeting bolted on. These functions reproduce that, deterministically.
def _typo(text, rng):
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) > 4]
    if not idx:
        return text
    i = rng.choice(idx)
    w = words[i]
    j = rng.randrange(1, len(w) - 1)
    words[i] = w[:j] + w[j + 1 :]  # drop one letter
    return " ".join(words)


PREFIXES = [
    "Hi, quick question - ",
    "Hey, could you help me with this: ",
    "Sorry to bother you, but ",
    "One more thing, ",
    "Please answer the following: ",
]


def make_duplicates(bases, rng):
    """40 repeat requests built from 40 of the base prompts.

    Kinds are fixed so the report can show which cache stage catches which kind.
    """
    kinds = (
        ["identical"] * 5
        + ["case"] * 5
        + ["whitespace"] * 5
        + ["punctuation"] * 5
        + ["greeting"] * 8
        + ["typo"] * 6
        + ["reordered"] * 6
    )
    rng.shuffle(kinds)
    chosen = rng.sample(bases, len(kinds))
    out = []
    for kind, base in zip(kinds, chosen):
        text = base["text"]
        if kind == "identical":
            new = text
        elif kind == "case":
            new = text.lower()
        elif kind == "whitespace":
            new = "  " + text.replace(" ", "  ", 4) + "\n\n"
        elif kind == "punctuation":
            new = text.rstrip(".") + "??"
        elif kind == "greeting":
            new = rng.choice(PREFIXES) + text[0].lower() + text[1:]
        elif kind == "typo":
            new = _typo(text, rng)
        elif kind == "reordered":
            # move the last sentence to the front, as people often do
            parts = [p for p in text.split(". ") if p]
            new = (parts[-1] + ". " + ". ".join(parts[:-1])).strip() if len(parts) > 1 else text
        else:
            raise ValueError(kind)
        out.append({"base_id": base["id"], "kind": kind, "text": new})
    return out


def main():
    rng = random.Random(SEED)
    dolly = fetch_rows(DOLLY, "default", "train", range(0, 6000, 1000))
    gsm = fetch_rows(GSM8K, "main", "test", [0, 100, 200])

    base = build_dolly_prompts(dolly, rng) + build_gsm8k_prompts(gsm, rng)
    for i, p in enumerate(base):
        p["id"] = f"p{i + 1:02d}"

    dups = make_duplicates(base, rng)

    requests = [{"id": p["id"], "base_id": p["id"], "kind": "original", "text": p["text"]} for p in base]
    for j, d in enumerate(dups):
        requests.append(
            {
                "id": f"r{j + 1:02d}",
                "base_id": d["base_id"],
                "kind": d["kind"],
                "text": d["text"],
            }
        )
    rng.shuffle(requests)

    DATA.mkdir(exist_ok=True)
    with open(DATA / "prompts.jsonl", "w") as f:
        for p in base:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(DATA / "requests.jsonl", "w") as f:
        for r in requests:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(base)} base prompts and {len(requests)} requests")


if __name__ == "__main__":
    main()
