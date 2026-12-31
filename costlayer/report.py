"""Build the report from the outcomes the pipeline actually produced."""
import csv
import json
from collections import Counter

from . import pricing, router


def _money(x):
    return f"${x:,.6f}"


def _inr(x):
    return f"₹{pricing.to_inr(x):,.4f}"


def summarise(outcomes, labels=None):
    n = len(outcomes)
    hits = Counter(o.cache_hit for o in outcomes if o.cache_hit)
    hit_count = sum(hits.values())

    misses = [o for o in outcomes if not o.cache_hit]
    before = sum(o.tokens_in_before for o in misses)
    after = sum(o.tokens_in_after for o in misses)
    trimmed_sys = [o for o in misses if o.trim_stats]
    sys_before = sum(o.trim_stats.get("system_before", 0) for o in trimmed_sys)
    sys_after = sum(o.trim_stats.get("system_after", 0) for o in trimmed_sys)

    cost_a = sum(o.cost_before_usd for o in outcomes)  # always expensive, untrimmed, no cache
    cost_b = sum(
        pricing.cost_usd(pricing.CHEAP, o.tokens_in_before, o.tokens_out_baseline) for o in outcomes
    )  # always cheap, untrimmed, no cache
    cost_c = sum(o.cost_after_usd for o in outcomes)  # the layer

    routed = [o for o in misses if o.model in (pricing.CHEAP, pricing.EXPENSIVE)]
    split = Counter(o.model for o in routed)

    rules = Counter()
    for o in misses:
        for k, v in (o.trim_stats.get("removed") or {}).items():
            rules[k] += v

    summary = {
        "requests": n,
        "cache_hits": hit_count,
        "cache_hit_rate": hit_count / n if n else 0,
        "cache_by_stage": dict(hits),
        "cache_wrong_hits": sum(1 for o in outcomes if o.wrong_hit),
        "misses": len(misses),
        "tokens_in_before_misses": before,
        "tokens_in_after_misses": after,
        "input_token_reduction": (before - after) / before if before else 0,
        "system_tokens_before": sys_before,
        "system_tokens_after": sys_after,
        "system_reduction": (sys_before - sys_after) / sys_before if sys_before else 0,
        "trim_by_rule": dict(rules),
        "routing_split": dict(split),
        "cheap_share_of_misses": split.get(pricing.CHEAP, 0) / len(routed) if routed else 0,
        "cost_always_expensive": cost_a,
        "cost_always_cheap": cost_b,
        "cost_layer": cost_c,
        "saved_vs_expensive": cost_a - cost_c,
        "saved_vs_expensive_pct": (cost_a - cost_c) / cost_a if cost_a else 0,
        "saved_vs_cheap_pct": (cost_b - cost_c) / cost_b if cost_b else 0,
        "saved_inr": pricing.to_inr(cost_a - cost_c),
        "output_tokens": sum(o.tokens_out for o in outcomes),
    }
    summary.update(routing_quality(misses, labels))
    return summary


def routing_quality(misses, labels):
    """How often did the router agree with my hand labels, and what did errors cost?"""
    if not labels:
        return {}
    rows = [o for o in misses if o.base_id in labels]
    if not rows:
        return {}
    tp = fp = tn = fn = 0
    wrong_hard = []  # labelled hard, sent to the cheap model: quality risk
    for o in rows:
        hard = labels[o.base_id]["difficulty"] == "hard"
        up = o.model == pricing.EXPENSIVE
        if hard and up:
            tp += 1
        elif hard and not up:
            fn += 1
            wrong_hard.append(o)
        elif not hard and up:
            fp += 1
        else:
            tn += 1
    total = tp + fp + tn + fn
    oracle_cost = 0.0
    for o in rows:
        want = pricing.EXPENSIVE if labels[o.base_id]["difficulty"] == "hard" else pricing.CHEAP
        oracle_cost += pricing.cost_usd(want, o.tokens_in_after, o.tokens_out)
    actual = sum(o.cost_after_usd for o in rows)
    return {
        "routing_evaluated": total,
        "routing_confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "routing_accuracy": (tp + tn) / total if total else 0,
        "hard_recall": tp / (tp + fn) if (tp + fn) else 0,
        "hard_precision": tp / (tp + fp) if (tp + fp) else 0,
        "hard_sent_to_cheap": len(wrong_hard),
        "easy_sent_to_expensive": fp,
        "oracle_cost_usd": oracle_cost,
        "routing_regret_usd": actual - oracle_cost,
        "labels_hard": sum(1 for k in labels if labels[k]["difficulty"] == "hard"),
        "labels_easy": sum(1 for k in labels if labels[k]["difficulty"] == "easy"),
    }


def write_outputs(outcomes, summary, out_dir, labels=None):
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "per_request.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "request_id", "base_prompt", "kind", "cache_hit", "model",
                "tokens_in_before", "tokens_in_after", "tokens_out",
                "cost_before_usd", "cost_after_usd", "saved_usd", "saved_inr",
                "route_score", "label",
            ]
        )
        for o in outcomes:
            label = (labels or {}).get(o.base_id, {}).get("difficulty", "")
            w.writerow(
                [
                    o.request_id, o.base_id, o.kind, o.cache_hit or "miss", o.model,
                    o.tokens_in_before, o.tokens_in_after, o.tokens_out,
                    f"{o.cost_before_usd:.8f}", f"{o.cost_after_usd:.8f}",
                    f"{o.saved_usd:.8f}", f"{pricing.to_inr(o.saved_usd):.6f}",
                    o.route_score, label,
                ]
            )

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    (out_dir / "report.md").write_text(render_markdown(outcomes, summary, labels))
    return out_dir / "report.md"


def render_markdown(outcomes, s, labels=None):
    L = []
    L.append("# Measured results\n")
    L.append(
        "Generated by `python run.py`. Every number below is a sum over the "
        f"{s['requests']} request records in `per_request.csv`.\n"
    )
    L.append("## Headline\n")
    L.append("| measure | value |")
    L.append("| --- | --- |")
    L.append(f"| requests | {s['requests']} |")
    L.append(f"| cache hit rate | {s['cache_hit_rate']:.1%} ({s['cache_hits']} of {s['requests']}) |")
    L.append(f"| hits that served a different prompt's answer | {s['cache_wrong_hits']} |")
    L.append(f"| input tokens, misses only, before | {s['tokens_in_before_misses']:,} |")
    L.append(f"| input tokens, misses only, after trimming | {s['tokens_in_after_misses']:,} |")
    L.append(f"| input token reduction from trimming | {s['input_token_reduction']:.1%} |")
    L.append(f"| system prompt tokens, before -> after | {s['system_tokens_before']:,} -> {s['system_tokens_after']:,} ({s['system_reduction']:.1%} smaller) |")
    L.append(f"| routing split on misses | {s['routing_split'].get(pricing.CHEAP,0)} cheap / {s['routing_split'].get(pricing.EXPENSIVE,0)} expensive |")
    L.append(f"| cost if every request went to {pricing.EXPENSIVE}, untrimmed, no cache | {_money(s['cost_always_expensive'])} ({_inr(s['cost_always_expensive'])}) |")
    L.append(f"| cost if every request went to {pricing.CHEAP}, untrimmed, no cache | {_money(s['cost_always_cheap'])} ({_inr(s['cost_always_cheap'])}) |")
    L.append(f"| cost with the layer | {_money(s['cost_layer'])} ({_inr(s['cost_layer'])}) |")
    L.append(f"| **saved vs always-expensive** | **{_money(s['saved_vs_expensive'])} ({_inr(s['saved_vs_expensive'])}) = {s['saved_vs_expensive_pct']:.1%}** |")
    multiple = s["cost_layer"] / s["cost_always_cheap"] if s["cost_always_cheap"] else 0
    L.append(f"| compared with always-cheap | {multiple:.2f}x the cost of sending everything to {pricing.CHEAP} (what routing buys you) |")
    L.append("")

    L.append("## Cache, stage by stage\n")
    L.append("| stage | hits | what it catches |")
    L.append("| --- | --- | --- |")
    stage_desc = {
        "exact": "byte-identical repeat",
        "normalized": "same text after case, spacing, greeting and punctuation normalisation",
        "near": "shingle similarity >= threshold, e.g. a typo in one word",
    }
    for k in ("exact", "normalized", "near"):
        L.append(f"| {k} | {s['cache_by_stage'].get(k,0)} | {stage_desc[k]} |")
    L.append(f"| miss | {s['misses']} | went to a model |")
    L.append("")

    if s.get("trim_by_rule"):
        L.append("## Where the trimming came from\n")
        L.append("| rule | tokens removed |")
        L.append("| --- | --- |")
        for k, v in sorted(s["trim_by_rule"].items(), key=lambda kv: -kv[1]):
            L.append(f"| {k} | {v:,} |")
        L.append("")

    if s.get("routing_evaluated"):
        c = s["routing_confusion"]
        L.append("## Did the router get it right?\n")
        L.append(
            f"Checked against {s['routing_evaluated']} hand labels "
            f"({s['labels_hard']} hard, {s['labels_easy']} easy).\n"
        )
        L.append("| | sent to expensive | sent to cheap |")
        L.append("| --- | --- | --- |")
        L.append(f"| labelled hard | {c['tp']} | {c['fn']} |")
        L.append(f"| labelled easy | {c['fp']} | {c['tn']} |")
        L.append("")
        L.append(f"- accuracy: {s['routing_accuracy']:.1%}")
        L.append(f"- hard-request recall: {s['hard_recall']:.1%} (of hard requests, how many went up)")
        L.append(f"- hard-request precision: {s['hard_precision']:.1%}")
        L.append(f"- {s['hard_sent_to_cheap']} hard requests were answered by the cheap model (quality risk)")
        L.append(f"- {s['easy_sent_to_expensive']} easy requests were paid for at the expensive rate (waste)")
        L.append(
            f"- cost of these {s['routing_evaluated']} requests: {_money(s['oracle_cost_usd'] + s['routing_regret_usd'])}, "
            f"oracle (label-perfect router): {_money(s['oracle_cost_usd'])}, "
            f"regret: {_money(s['routing_regret_usd'])}"
        )
        L.append("")

    L.append("## The ten requests that saved the most\n")
    L.append("| request | prompt | cache | model | tokens in | tokens out | cost before | cost after |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for o in sorted(outcomes, key=lambda o: -o.saved_usd)[:10]:
        L.append(
            f"| {o.request_id} | {o.base_id} | {o.cache_hit or '-'} | {o.model} | "
            f"{o.tokens_in_before:,} -> {o.tokens_in_after:,} | {o.tokens_out} | "
            f"{_money(o.cost_before_usd)} | {_money(o.cost_after_usd)} |"
        )
    L.append("")
    return "\n".join(L)
