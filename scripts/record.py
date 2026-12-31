"""Record real answers, once, so the project can be re-run for free.

This is the only script that talks to a model. It sends each base prompt
through the same trimming the pipeline uses, keeps the answer and the token
counts the provider reported, and appends them to data/recorded_responses.jsonl.
After that, run.py replays the file and needs no network and no money.

The endpoint below is a free, keyless OpenAI-compatible service. Any other
OpenAI-compatible endpoint works: point --base-url at it and pass --api-key, or
point it at a local Ollama / llama.cpp server (http://localhost:11434/v1), which
is the free offline option.

    python scripts/record.py --limit 3          # smoke test
    python scripts/record.py                    # record all base prompts
    python scripts/record.py --offset 30 --limit 20   # continue in chunks
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from costlayer import tokens  # noqa: E402
from costlayer.backends import LocalTransformersBackend, OpenAICompatBackend  # noqa: E402
from costlayer.trim import trim  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", default=str(ROOT / "data/prompts.jsonl"))
    p.add_argument("--system", default=str(ROOT / "data/system_prompt.txt"))
    p.add_argument("--out", default=str(ROOT / "data/recorded_responses.jsonl"))
    p.add_argument("--backend", choices=["local", "openai"], default="local")
    p.add_argument("--local-model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--base-url", default="https://text.pollinations.ai/openai")
    p.add_argument("--model", default="openai-fast")
    p.add_argument("--api-key-env", default="LLM_API_KEY")
    p.add_argument("--max-tokens", type=int, default=220)
    p.add_argument("--sleep", type=float, default=0.0)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    system_prompt = Path(args.system).read_text()
    prompts = [json.loads(line) for line in open(args.prompts) if line.strip()]
    prompts = prompts[args.offset :]
    if args.limit:
        prompts = prompts[: args.limit]

    if args.backend == "local":
        backend = LocalTransformersBackend(args.local_model, max_new_tokens=args.max_tokens)
        host = f"local:{args.local_model}"
    else:
        backend = OpenAICompatBackend(
            args.base_url, args.model, api_key=os.environ.get(args.api_key_env), max_tokens=args.max_tokens
        )
        host = urllib.parse.urlparse(args.base_url).netloc

    # appended per row, so a slow endpoint can be recorded in chunks
    out = open(args.out, "a" if args.offset else "w")
    written = 0
    for i, prompt in enumerate(prompts, 1):
        sys_t, usr_t, _ = trim(system_prompt, prompt["text"])
        reply = backend.complete(
            prompt["id"],
            args.model,
            [{"role": "system", "content": sys_t}, {"role": "user", "content": usr_t}],
        )
        row = {
            "prompt_id": prompt["id"],
            "source": prompt["source"],
            "text": reply.text,
            "completion_tokens": reply.completion_tokens or tokens.count(reply.text),
            "model_reported": reply.model_reported,
            "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "endpoint": host,
            "request_tokens": tokens.count_prompt(sys_t, usr_t),
        }
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
        written += 1
        print(f"{i:3d}/{len(prompts)} {prompt['id']} {len(reply.text):5d} chars  {reply.model_reported}")
        if i < len(prompts):
            time.sleep(args.sleep)

    out.close()
    print(f"\nwrote {written} answers to {args.out} from {host}")


if __name__ == "__main__":
    main()
