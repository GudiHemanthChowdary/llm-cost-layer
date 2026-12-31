"""Published prices, and the two model tiers the router chooses between.

Source: https://platform.openai.com/docs/pricing - fetched 31 December 2026,
Standard tier, short context (up to 272k input tokens). USD per 1M tokens.

    gpt-6.2-sol   input $2.00   output $10.00     <- the expensive tier
    gpt-6-luna    input $0.10   output $0.50      <- the cheap tier

That is a 20x gap on both input and output, which is what makes routing worth
doing at all. Prices are copied into code on purpose: a cost report that reads
its prices from a live API can silently change under you. The date is here so
the numbers can be re-checked.

Rupee conversion: 1 USD = 93.68 INR, ECB reference rate for 30 December 2026
via https://api.frankfurter.dev/v1/latest?base=USD&symbols=INR
"""
CHEAP = "gpt-6-luna"
EXPENSIVE = "gpt-6.2-sol"

PRICES_USD_PER_MTOK = {
    CHEAP: {"input": 0.10, "output": 0.50},
    EXPENSIVE: {"input": 2.00, "output": 10.00},
}

USD_TO_INR = 93.68
FX_SOURCE = "ECB reference rate via frankfurter.dev, 2026-12-30"
PRICE_SOURCE = "platform.openai.com/docs/pricing, Standard tier, fetched 2026-12-31"


def cost_usd(model, input_tokens, output_tokens):
    """What a call would cost at published prices, in USD."""
    p = PRICES_USD_PER_MTOK[model]
    return (input_tokens / 1_000_000) * p["input"] + (output_tokens / 1_000_000) * p["output"]


def to_inr(usd):
    return usd * USD_TO_INR
