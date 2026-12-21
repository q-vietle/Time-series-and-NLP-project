"""Zero-/few-shot sentiment annotation with a local LLM via Ollama.

Design choices:
  * Few-shot examples are given as prior chat turns (user tweet -> assistant
    JSON), which small models follow more reliably than examples in one blob.
  * Output is constrained by a JSON schema (Ollama ``format``) so every
    answer parses to one of three labels.
  * temperature=0 + fixed seed -> repeatable labels.
  * Results are cached on disk keyed by (model, prompt, text), so re-runs and
    interrupted runs never pay for the same tweet twice.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

from .config import SentimentConfig
from .tweeteval import LABELS, few_shot_examples

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert annotator of social-media sentiment.
Classify the overall sentiment expressed by the author of the tweet as one of:
- positive: approval, hope, relief, gratitude, excitement, support
- negative: fear, anger, distrust, sadness, complaint, criticism, sarcasm
- neutral: factual reports, news headlines, questions or statements without a clear attitude
Judge the author's attitude, not the topic: a neutral news headline about side
effects is neutral. Sarcasm counts as its intended meaning.
Respond only with JSON: {"label": "positive" | "neutral" | "negative"}"""

SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": LABELS}},
    "required": ["label"],
}

ChatFn = Callable[[list[dict]], str]


def build_messages(text: str, shots: Iterable[dict]) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s in shots:
        msgs.append({"role": "user", "content": f"Tweet: {s['text']}"})
        msgs.append({"role": "assistant", "content": json.dumps({"label": s["label"]})})
    msgs.append({"role": "user", "content": f"Tweet: {text}"})
    return msgs


def parse_label(raw: str) -> str | None:
    try:
        label = json.loads(raw).get("label", "").strip().lower()
    except (json.JSONDecodeError, AttributeError):
        return None
    return label if label in LABELS else None


def ollama_chat(cfg: SentimentConfig) -> ChatFn:
    """Return a function that sends one chat request to Ollama's /api/chat."""
    url = cfg.host.rstrip("/") + "/api/chat"

    def chat(messages: list[dict]) -> str:
        body = json.dumps({
            "model": cfg.model,
            "messages": messages,
            "format": SCHEMA,
            "stream": False,
            "options": {"temperature": cfg.temperature, "seed": cfg.seed},
        }).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=cfg.timeout) as resp:
            return json.loads(resp.read())["message"]["content"]

    return chat


class LLMAnnotator:
    def __init__(self, cfg: SentimentConfig, chat: ChatFn | None = None, shots: list[dict] | None = None):
        self.cfg = cfg
        self.chat = chat or ollama_chat(cfg)
        if shots is None:
            shots = []
            if cfg.mode == "few_shot":
                shots = few_shot_examples(cfg.tweeteval_dir, cfg.shots_per_class, cfg.seed)
                shots += list(cfg.domain_examples)
            elif cfg.mode != "zero_shot":
                raise ValueError(f"Unknown sentiment.mode: {cfg.mode}")
        self.shots = shots
        prompt_id = json.dumps([cfg.model, SYSTEM_PROMPT, self.shots, cfg.temperature, cfg.seed], sort_keys=True)
        self._prompt_hash = hashlib.sha1(prompt_id.encode()).hexdigest()[:12]
        self._cache_path = Path(cfg.cache_path)
        self._cache = self._load_cache()
        self._lock = threading.Lock()

    def _key(self, text: str) -> str:
        return hashlib.sha1(f"{self._prompt_hash}|{text}".encode()).hexdigest()

    def _load_cache(self) -> dict[str, str]:
        if not self._cache_path.exists():
            return {}
        cache = {}
        with open(self._cache_path, encoding="utf-8") as fh:
            for line_number, line in enumerate(fh, 1):
                try:
                    rec = json.loads(line)
                    if rec["label"] in LABELS:
                        cache[rec["key"]] = rec["label"]
                except (ValueError, KeyError, TypeError):
                    log.warning("Skip malformed cache record at line %d", line_number)
        return cache

    def _store(self, key: str, label: str):
        with self._lock:
            self._cache[key] = label
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            # A killed process may leave an unterminated JSON record. Start a new
            # line so subsequent valid records remain readable on the next run.
            needs_newline = False
            if self._cache_path.exists() and self._cache_path.stat().st_size:
                with open(self._cache_path, "rb") as fh:
                    fh.seek(-1, 2)
                    needs_newline = fh.read(1) != b"\n"
            with open(self._cache_path, "a", encoding="utf-8") as fh:
                if needs_newline:
                    fh.write("\n")
                fh.write(json.dumps({"key": key, "label": label}) + "\n")

    def label_one(self, text: str) -> str | None:
        key = self._key(text)
        if key in self._cache:
            return self._cache[key]
        messages = build_messages(text, self.shots)
        for attempt in range(self.cfg.max_retries + 1):
            try:
                label = parse_label(self.chat(messages))
            except Exception as exc:  # network / server errors: retry
                log.debug("attempt %d failed: %s", attempt, exc)
                label = None
            if label:
                self._store(key, label)
                return label
        log.warning("No valid label after %d attempts: %.60s", self.cfg.max_retries + 1, text)
        return None

    def label_many(self, texts: list[str]) -> list[str | None]:
        n_cached = sum(self._key(t) in self._cache for t in texts)
        log.info("Annotating %d tweets with %s (%s, %d shots); %d cached",
                 len(texts), self.cfg.model, self.cfg.mode, len(self.shots), n_cached)
        with ThreadPoolExecutor(max_workers=max(1, self.cfg.workers)) as pool:
            return list(pool.map(self.label_one, texts))
