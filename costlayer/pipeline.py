"""The pipeline: one request in, one outcome out.

Order of operations, and why it is this order:

  1. count the tokens of the request as it would have been sent with no layer
  2. ask the cache (three stages, cheapest first)
  3. on a miss, trim the prompt and count again
  4. route on the trimmed text and pick a model
  5. call the model, count the output, price both paths
  6. store the answer in the cache for the next request

Every outcome keeps the before and after numbers next to each other, so the
report is a sum over the same records the run produced. Nothing in the report
is recomputed from a formula the pipeline did not actually use.
"""
from dataclasses import dataclass, field

from . import normalize, pricing, tokens
from .cache import PromptCache
from .router import route, score
from .trim import trim


@dataclass
class Config:
    use_cache: bool = True
    use_trim: bool = True
    use_router: bool = True
    near_dup_threshold: float = 0.80
    max_examples: int = 2
    route_threshold: float = 0.5
    strip_quoted_history: bool = False
    fixed_model: str = None  # set to force one tier, used by the ablations


@dataclass
class Outcome:
    request_id: str
    base_id: str
    kind: str
    cache_hit: str  # "", "exact", "normalized", "near"
    similarity: float
    model: str  # tier that answered, or "cache"
    route_score: float
    tokens_in_before: int
    tokens_in_after: int
    tokens_out: int
    tokens_out_baseline: int
    wrong_hit: bool
    cost_before_usd: float
    cost_after_usd: float
    trim_stats: dict = field(default_factory=dict)

    @property
    def saved_usd(self):
        return self.cost_before_usd - self.cost_after_usd


def full_prompt(system, user):
    return system.rstrip() + "\n\n" + user.strip()


def run(requests, prompts_by_id, system_prompt, backend, config=None):
    config = config or Config()
    # the cache is namespaced by the system prompt: change the system prompt and
    # every entry is invalid, which is the behaviour you want
    cache = PromptCache(
        namespace=normalize.raw_key(system_prompt), near_dup_threshold=config.near_dup_threshold
    )
    outcomes = []

    for req in requests:
        text = req["text"]
        base_id = req.get("base_id") or req["id"]
        prompt = full_prompt(system_prompt, text)
        tokens_in_before = tokens.count_prompt(system_prompt, text)
        base_out = backend.completion_tokens_for(base_id)

        hit = cache.lookup(text) if config.use_cache else None
        if hit is not None:
            cached_out = hit.value.get("tokens_out", base_out)
            outcomes.append(
                Outcome(
                    request_id=req["id"],
                    base_id=base_id,
                    kind=req["kind"],
                    cache_hit=hit.kind,
                    similarity=round(hit.similarity, 3),
                    model="cache",
                    route_score=0.0,
                    tokens_in_before=tokens_in_before,
                    tokens_in_after=0,
                    tokens_out=0,
                    tokens_out_baseline=cached_out,
                    wrong_hit=hit.value.get("prompt_id") != base_id,
                    cost_before_usd=pricing.cost_usd(pricing.EXPENSIVE, tokens_in_before, cached_out),
                    cost_after_usd=0.0,
                )
            )
            continue

        if config.use_trim:
            sys_t, usr_t, tstats = trim(
                system_prompt, text,
                max_examples=config.max_examples,
                strip_quoted_history=config.strip_quoted_history,
            )
        else:
            sys_t, usr_t, tstats = system_prompt, text, {}

        tokens_in_after = tokens.count_prompt(sys_t, usr_t)

        if config.fixed_model:
            model, rscore = config.fixed_model, 0.0
        elif config.use_router:
            tier, rscore = route(usr_t, threshold=config.route_threshold)
            model = pricing.CHEAP if tier == "cheap" else pricing.EXPENSIVE
        else:
            model, rscore = pricing.EXPENSIVE, 0.0

        reply = backend.complete(
            base_id, model,
            [{"role": "system", "content": sys_t}, {"role": "user", "content": usr_t}],
        )

        outcomes.append(
            Outcome(
                request_id=req["id"],
                base_id=base_id,
                kind=req["kind"],
                cache_hit="",
                similarity=0.0,
                model=model,
                route_score=round(rscore, 3),
                tokens_in_before=tokens_in_before,
                tokens_in_after=tokens_in_after,
                tokens_out=reply.completion_tokens,
                tokens_out_baseline=reply.completion_tokens,
                wrong_hit=False,
                cost_before_usd=pricing.cost_usd(pricing.EXPENSIVE, tokens_in_before, reply.completion_tokens),
                cost_after_usd=pricing.cost_usd(model, tokens_in_after, reply.completion_tokens),
                trim_stats=tstats,
            )
        )
        cache.store(text, {"prompt_id": base_id, "answer": reply.text, "tokens_out": reply.completion_tokens})

    return outcomes, cache
