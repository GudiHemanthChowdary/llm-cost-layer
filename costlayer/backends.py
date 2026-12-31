"""Where answers come from.

Two backends with the same one-method interface, so the pipeline cannot tell
them apart:

  RecordedBackend      replays answers captured once from a real model, keyed by
                       prompt id. This is the default: it runs offline, costs
                       nothing, and gives the same numbers on every run.
  OpenAICompatBackend  calls any OpenAI-compatible /chat/completions endpoint:
                       a paid provider, a free hosted endpoint, or a local
                       Ollama / llama.cpp server on http://localhost:11434/v1.
  LocalTransformersBackend
                       runs a small open model on your own CPU with transformers.
                       Slow, no key, no network, no cost. This is what produced
                       data/recorded_responses.jsonl.

Being explicit about the difference matters: a recording is not a model. The
recorded text is one real model's answer to each prompt; it is replayed
unchanged whichever tier the router picks, so the rupee figures are honest
about tokens and prices but the answers are not each model's own output.
"""
import json
import urllib.request
from dataclasses import dataclass


@dataclass
class Reply:
    text: str
    completion_tokens: int
    model_reported: str = ""
    source: str = "recorded"


class RecordedBackend:
    def __init__(self, path):
        self.by_prompt = {}
        with open(path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    self.by_prompt[row["prompt_id"]] = row

    def complete(self, prompt_id, model, messages):
        row = self.by_prompt.get(prompt_id)
        if row is None:
            raise KeyError(f"no recorded answer for prompt {prompt_id}; run scripts/record.py")
        return Reply(
            text=row["text"],
            completion_tokens=row["completion_tokens"],
            model_reported=row.get("model_reported", ""),
            source="recorded",
        )

    def completion_tokens_for(self, prompt_id):
        row = self.by_prompt.get(prompt_id)
        return row["completion_tokens"] if row else 0


class OpenAICompatBackend:
    """POST {base_url}/chat/completions. Works with any provider that speaks this shape."""

    def __init__(self, base_url, model, api_key=None, timeout=120, max_tokens=400):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_tokens = max_tokens

    def complete(self, prompt_id, model, messages):
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": self.max_tokens,
            }
        ).encode()
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode())
        choice = payload["choices"][0]["message"]["content"]
        usage = payload.get("usage") or {}
        return Reply(
            text=choice,
            completion_tokens=int(usage.get("completion_tokens") or 0),
            model_reported=payload.get("model", ""),
            source="live",
        )

    def completion_tokens_for(self, prompt_id):
        return 0


class LocalTransformersBackend:
    """Free local inference on CPU.

    Needs the optional dependencies in requirements-local.txt (torch and
    transformers, about 1.2 GB of RAM for a 135M model). Imported lazily so the
    core project runs with tiktoken alone.
    """

    def __init__(self, model_name="HuggingFaceTB/SmolLM2-135M-Instruct", max_new_tokens=400):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
        self.model.eval()

    def complete(self, prompt_id, model, messages):
        enc = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        ids = enc["input_ids"]
        with self.torch.no_grad():
            out = self.model.generate(
                ids,
                attention_mask=enc.get("attention_mask"),
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )
        new = out[0][ids.shape[1] :]
        return Reply(
            text=self.tok.decode(new, skip_special_tokens=True),
            completion_tokens=int(new.shape[0]),
            model_reported=self.model_name,
            source="local",
        )

    def completion_tokens_for(self, prompt_id):
        return 0
