"""CLI entry point.

    python run.py                     # replay the recorded answers, write results/
    python run.py --ablation          # what each part contributes on its own
    python run.py --no-cache          # turn one part off
    python run.py --threshold 0.4     # move the routing cut-off

Nothing here spends money. The default backend replays recorded answers.
"""
import argparse
import json
from pathlib import Path

from costlayer import pricing, report
from costlayer.backends import OpenAICompatBackend, RecordedBackend
from costlayer.pipeline import Config, run

ROOT = Path(__file__).resolve().parent


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_config(args, **overrides):
    cfg = Config(
        use_cache=not args.no_cache,
        use_trim=not args.no_trim,
        use_router=not args.no_router,
        near_dup_threshold=args.near_dup_threshold,
        max_examples=args.max_examples,
        route_threshold=args.threshold,
        strip_quoted_history=args.strip_quoted_history,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def make_backend(args):
    if args.backend == "recorded":
        return RecordedBackend(args.recorded)
    return OpenAICompatBackend(args.base_url, args.model, api_key=args.api_key, max_tokens=args.max_tokens)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--requests", default=str(ROOT / "data/requests.jsonl"))
    p.add_argument("--prompts", default=str(ROOT / "data/prompts.jsonl"))
    p.add_argument("--system", default=str(ROOT / "data/system_prompt.txt"))
    p.add_argument("--labels", default=str(ROOT / "data/labels.jsonl"))
    p.add_argument("--recorded", default=str(ROOT / "data/recorded_responses.jsonl"))
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--backend", choices=["recorded", "live"], default="recorded")
    p.add_argument("--base-url", default="https://text.pollinations.ai/openai")
    p.add_argument("--model", default="openai-fast")
    p.add_argument("--api-key", default=None)
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--no-trim", action="store_true")
    p.add_argument("--no-router", action="store_true")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--near-dup-threshold", type=float, default=0.80)
    p.add_argument("--max-examples", type=int, default=2)
    p.add_argument("--strip-quoted-history", action="store_true")
    p.add_argument("--ablation", action="store_true")
    args = p.parse_args()

    requests = load_jsonl(args.requests)
    prompts = {row["id"]: row for row in load_jsonl(args.prompts)}
    system_prompt = Path(args.system).read_text()
    labels = {row["id"]: row for row in load_jsonl(args.labels)} if Path(args.labels).exists() else {}
    backend = make_backend(args)

    if args.ablation:
        print_ablation(requests, prompts, system_prompt, backend, args)
        return

    outcomes, cache = run(requests, prompts, system_prompt, backend, build_config(args))
    summary = report.summarise(outcomes, labels)
    path = report.write_outputs(outcomes, summary, Path(args.out), labels)
    print_summary(summary, cache)
    print(f"\nwrote {path}, {Path(args.out)/'per_request.csv'}, {Path(args.out)/'summary.json'}")


def print_summary(s, cache):
    print(f"requests                 {s['requests']}")
    print(f"cache hits               {s['cache_hits']} ({s['cache_hit_rate']:.1%})  {s['cache_by_stage']}")
    print(f"input tokens  before     {s['tokens_in_before_misses']:,}  (misses only)")
    print(f"              after      {s['tokens_in_after_misses']:,}  (-{s['input_token_reduction']:.1%})")
    print(f"system prompt tokens     {s['system_tokens_before']:,} -> {s['system_tokens_after']:,} (-{s['system_reduction']:.1%})")
    print(f"routing                  {s['routing_split']}")
    print(f"cost always-expensive    ${s['cost_always_expensive']:.6f}  (₹{pricing.to_inr(s['cost_always_expensive']):.4f})")
    print(f"cost always-cheap        ${s['cost_always_cheap']:.6f}  (₹{pricing.to_inr(s['cost_always_cheap']):.4f})")
    print(f"cost with layer          ${s['cost_layer']:.6f}  (₹{pricing.to_inr(s['cost_layer']):.4f})")
    print(f"saved vs always-expensive ${s['saved_vs_expensive']:.6f} = {s['saved_vs_expensive_pct']:.1%}  (₹{s['saved_inr']:.4f})")
    if s.get("routing_evaluated"):
        print(
            f"routing accuracy         {s['routing_accuracy']:.1%} "
            f"({s['routing_evaluated']} labels, {s['hard_sent_to_cheap']} hard->cheap)"
        )


def print_ablation(requests, prompts, system_prompt, backend, args):
    configs = [
        ("no layer", dict(use_cache=False, use_trim=False, use_router=False)),
        ("cache only", dict(use_cache=True, use_trim=False, use_router=False)),
        ("trim only", dict(use_cache=False, use_trim=True, use_router=False)),
        ("router only", dict(use_cache=False, use_trim=False, use_router=True)),
        ("all three", dict(use_cache=True, use_trim=True, use_router=True)),
    ]
    rows = []
    for name, flags in configs:
        cfg = build_config(args, **flags)
        outcomes, _ = run(requests, prompts, system_prompt, backend, cfg)
        s = report.summarise(outcomes, {})
        rows.append((name, s))

    base = rows[0][1]["cost_layer"]
    print(f"{'config':<12} {'cost USD':>11} {'cost INR':>10} {'vs no layer':>12} {'cache hit':>10} {'cheap share':>12}")
    for name, s in rows:
        saved = (base - s["cost_layer"]) / base if base else 0
        print(
            f"{name:<12} {s['cost_layer']:>11.6f} {pricing.to_inr(s['cost_layer']):>10.4f} "
            f"{saved:>11.1%} {s['cache_hit_rate']:>10.1%} {s['cheap_share_of_misses']:>12.1%}"
        )


if __name__ == "__main__":
    main()
