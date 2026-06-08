"""LLM text augmentation.

To diversify the paired descriptions, generate
``k`` paraphrases per motion using the template::

    The following one or multiple descriptions are describing the same human
    activities: <motion descriptions>. Generate k paraphrases to describe the
    same activities.

Querying an LLM for every sequence at training time is slow and non-reproducible,
so the recommended workflow is to *pre-compute* paraphrases offline into a cache
(``{motion_id: [paraphrase, ...]}``) and sample from the original + cached set
during training. This module supports both: an offline cache lookup and an
optional live OpenAI client.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

PROMPT_TEMPLATE = (
    "The following one or multiple descriptions are describing the same human "
    "activities: {descriptions}. Generate {k} paraphrases to describe the same "
    "activities."
)


class TextAugmenter:
    def __init__(
        self,
        cache_path: str | Path | None = None,
        k: int = 3,
        prob: float = 0.5,
        seed: int | None = None,
    ):
        self.k = k
        self.prob = prob
        self._rng = random.Random(seed)
        self.cache: dict[str, list[str]] = {}
        if cache_path is not None and Path(cache_path).exists():
            with open(cache_path) as f:
                self.cache = json.load(f)

    def maybe_augment(self, base: str, all_originals: list[str]) -> str:
        """Return either an original description or a cached paraphrase."""
        pool = list(all_originals)
        if base in self.cache:
            pool.extend(self.cache[base])
        if self._rng.random() < self.prob and pool:
            return self._rng.choice(pool)
        return base

    @staticmethod
    def build_prompt(descriptions: list[str], k: int = 3) -> str:
        return PROMPT_TEMPLATE.format(descriptions="; ".join(descriptions), k=k)


def precompute_paraphrases(
    index_path: str | Path,
    out_path: str | Path,
    k: int = 3,
    model: str = "gpt-3.5-turbo",
    client=None,
) -> None:
    """Offline pass: query an LLM once per motion and cache the paraphrases.

    ``client`` should expose ``client.chat.completions.create(...)`` compatible
    with the OpenAI SDK. Left injectable so this stays testable / offline-safe.
    """
    if client is None:  # pragma: no cover - requires network + credentials
        from openai import OpenAI

        client = OpenAI()

    with open(index_path) as f:
        index = json.load(f)

    cache: dict[str, list[str]] = {}
    for entry in index:
        for desc in entry["texts"]:
            if desc in cache:
                continue
            prompt = TextAugmenter.build_prompt([desc], k=k)
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.choices[0].message.content
            cache[desc] = [line.strip(" -\t") for line in text.splitlines() if line.strip()]

    with open(out_path, "w") as f:
        json.dump(cache, f, indent=2)
