"""Small unit tests. Run: python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from costlayer import normalize, pricing, tokens  # noqa: E402
from costlayer.backends import Reply  # noqa: E402
from costlayer.cache import PromptCache  # noqa: E402
from costlayer.pipeline import Config, run  # noqa: E402
from costlayer.router import route  # noqa: E402
from costlayer.trim import protected_sentences_intact, trim  # noqa: E402

SYSTEM = Path(__file__).resolve().parent.parent.joinpath("data/system_prompt.txt").read_text()


class StubBackend:
    def __init__(self, out_tokens=40):
        self.out_tokens = out_tokens
        self.calls = []

    def complete(self, prompt_id, model, messages):
        self.calls.append((prompt_id, model))
        return Reply(text="stub answer", completion_tokens=self.out_tokens, source="stub")

    def completion_tokens_for(self, prompt_id):
        return self.out_tokens


class TestNormalisation(unittest.TestCase):
    def test_trivial_differences_normalise_together(self):
        a = "How do I reset my password?"
        b = "  hey, could you please tell me how do I reset my password?? "
        self.assertEqual(normalize.normalize(a), normalize.normalize(b))

    def test_maths_operators_are_not_stripped(self):
        self.assertNotEqual(normalize.normalize("3+4"), normalize.normalize("3 4"))


class TestCache(unittest.TestCase):
    def test_three_stages(self):
        base = (
            "How do I reset the password on my account after I have forgotten the old one "
            "and no longer have access to the email address on file?"
        )
        c = PromptCache(near_dup_threshold=0.8)
        c.store(base, {"answer": "a"})
        self.assertEqual(c.lookup(base).kind, "exact")
        self.assertEqual(c.lookup(base.lower()).kind, "normalized")
        # one typo: not exact, not normalised, but close enough
        hit = c.lookup(base.replace("forgotten", "forgoten"))
        self.assertEqual(hit.kind, "near")

    def test_unrelated_prompt_misses(self):
        c = PromptCache(near_dup_threshold=0.8)
        c.store("How do I reset the password on my account?", {"answer": "a"})
        self.assertIsNone(c.lookup("What is the capital of Peru?"))


class TestTrim(unittest.TestCase):
    def test_it_actually_removes_tokens(self):
        _, _, stats = trim(SYSTEM, "Short question?")
        self.assertLess(stats["tokens_after"], stats["tokens_before"])
        self.assertGreater(stats["system_before"] - stats["system_after"], 50)

    def test_safety_lines_survive(self):
        trimmed_sys, _, _ = trim(SYSTEM, "hello")
        ok, missing = protected_sentences_intact(SYSTEM, trimmed_sys)
        self.assertTrue(ok, f"dropped a protected line: {missing}")

    def test_user_text_is_never_truncated(self):
        long_doc = "word " * 500
        _, usr, _ = trim(SYSTEM, long_doc)
        self.assertEqual(len(usr.split()), len(long_doc.split()))


class TestRouter(unittest.TestCase):
    def test_maths_goes_up_and_extraction_goes_down(self):
        hard = (
            "Jean has 30 lollipops. Jean eats 2 of the lollipops. With the remaining "
            "lollipops, Jean wants to package 2 lollipops in one bag. How many bags can Jean fill?"
        )
        easy = "Summarize this document: The museum opened in 1994 in Ankara, Turkey."
        self.assertEqual(route(hard)[0], "expensive")
        self.assertEqual(route(easy)[0], "cheap")


class TestPricing(unittest.TestCase):
    def test_cost_of_a_million_tokens_each_way(self):
        self.assertAlmostEqual(pricing.cost_usd(pricing.CHEAP, 1_000_000, 0), 0.10)
        self.assertAlmostEqual(pricing.cost_usd(pricing.EXPENSIVE, 0, 1_000_000), 10.00)

    def test_inr_conversion_uses_the_recorded_rate(self):
        self.assertAlmostEqual(pricing.to_inr(1.0), 93.68)


class TestPipeline(unittest.TestCase):
    def test_duplicate_requests_hit_the_cache_and_cost_nothing(self):
        reqs = [
            {"id": "a", "base_id": "p1", "kind": "original", "text": "What is a hand jam?"},
            {"id": "b", "base_id": "p1", "kind": "identical", "text": "What is a hand jam?"},
        ]
        prompts = {"p1": {"id": "p1"}}
        backend = StubBackend()
        outcomes, _ = run(reqs, prompts, SYSTEM, backend, Config())
        self.assertEqual(outcomes[0].cache_hit, "")
        self.assertEqual(outcomes[1].cache_hit, "exact")
        self.assertEqual(outcomes[1].cost_after_usd, 0.0)
        self.assertEqual(len(backend.calls), 1)

    def test_layer_costs_less_than_the_naive_baseline(self):
        reqs = [{"id": "a", "base_id": "p1", "kind": "original", "text": "What is a hand jam?"}]
        outcomes, _ = run(reqs, {"p1": {}}, SYSTEM, StubBackend(), Config())
        self.assertLess(outcomes[0].cost_after_usd, outcomes[0].cost_before_usd)

    def test_token_counting_is_stable(self):
        self.assertEqual(tokens.count("hello world"), tokens.count("hello world"))


if __name__ == "__main__":
    unittest.main()
