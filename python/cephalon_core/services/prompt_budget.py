"""Bound complete rendered requests and keep token counts free of user text."""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import threading
import time
from urllib.parse import urlsplit
from urllib.request import Request

from .inference_http import urlopen

from ..schemas import Message
from . import chat_privacy, models


MAX_CACHED_COUNTS = 128
COUNT_TTL_SECONDS = 300
PROBE_BACKOFF_SECONDS = 30
TOKENIZER_TIMEOUT_SECONDS = 1.5
TEMPLATE_MARGIN = 64
MAX_HISTORY_MESSAGES = 8
MIN_OUTPUT_TOKENS = 512


@dataclass(frozen=True)
class TokenCount:
    tokens: int
    method: str
    cached: bool = False


@dataclass(frozen=True)
class PackedRequest:
    messages: list[dict[str, str]]
    count: TokenCount
    output_tokens: int
    context_window: int
    history_count: int
    packing_ms: float


class PromptTooLong(ValueError):
    """The current question or an indivisible request exceeds its context."""


class RenderedTokenCounter:
    """Use the active local server's chat template and tokenizer when available.

    Cache keys are digests of the entire message array. Cache entries contain
    no rendered prompts or evidence. A failed probe temporarily switches the
    model to the conservative byte count, so a missing endpoint costs one try.
    """

    def __init__(self, endpoint: str, model: str, headers: dict | None = None):
        self.endpoint = endpoint
        self.model = model
        self._headers = headers or {}
        self._cache: OrderedDict[bytes, tuple[float, int]] = OrderedDict()
        self._retry_after = 0.0
        self._lock = threading.Lock()

    def _request(self, path: str, body: dict):
        request = Request(
            self.endpoint + path,
            data=json.dumps({"model": self.model, **body}, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", **self._headers}, method="POST",
        )
        with urlopen(request, timeout=TOKENIZER_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read())
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object.")
        return payload

    def count(self, messages: list[dict[str, str]]) -> TokenCount:
        if self.endpoint:
            key = hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode("utf-8")).digest()
            now = time.monotonic()
            with self._lock:
                entry = self._cache.get(key)
                if entry and entry[0] > now:
                    self._cache.move_to_end(key)
                    return TokenCount(entry[1], "llama_template", True)
                probe = now >= self._retry_after
            if probe:
                try:
                    rendered = self._request("/apply-template", {"messages": messages}).get("prompt")
                    if not isinstance(rendered, str) or not rendered:
                        raise ValueError("The server omitted the rendered prompt.")
                    tokens = self._request("/tokenize", {
                        "content": rendered, "add_special": False, "parse_special": True,
                    }).get("tokens")
                    if not isinstance(tokens, list) or not tokens or not all(type(t) is int for t in tokens):
                        raise ValueError("The server omitted the token IDs.")
                except (OSError, ValueError, TypeError):
                    with self._lock:
                        self._retry_after = time.monotonic() + PROBE_BACKOFF_SECONDS
                else:
                    with self._lock:
                        self._cache[key] = (now + COUNT_TTL_SECONDS, len(tokens))
                        if len(self._cache) > MAX_CACHED_COUNTS:
                            self._cache.popitem(last=False)
                    return TokenCount(len(tokens), "llama_template")
        # A UTF-8 byte is the smallest byte-fallback token for common GGUF
        # tokenizers. Add an allowance for unknown wrappers and role markers.
        size = 128 + sum(32 + len(m["content"].encode("utf-8")) for m in messages)
        return TokenCount(size, "utf8_upper_bound")


def counter_for(app_state) -> RenderedTokenCounter:
    model = getattr(app_state, "active_model_name", None)
    if not model:
        return RenderedTokenCounter("", "")
    server = models.server_settings(app_state)
    endpoint = server.server_url
    # Feature detection should never send extra copies of a local library to
    # an arbitrary remote OpenAI-compatible endpoint.
    if server.cloud or urlsplit(endpoint).hostname not in {"127.0.0.1", "::1", "localhost"}:
        return RenderedTokenCounter("", model)
    if chat_privacy.private():
        return RenderedTokenCounter(endpoint, model, models.server_headers(app_state, server))
    counter = getattr(app_state, "_prompt_token_counter", None)
    if not counter or (counter.endpoint, counter.model) != (endpoint, model):
        counter = RenderedTokenCounter(endpoint, model, models.server_headers(app_state, server))
        app_state._prompt_token_counter = counter
    return counter


def desired_output(context_window: int, requested: int) -> int:
    return min(requested, max(MIN_OUTPUT_TOKENS, context_window // 2))


def pack_request(
    counter: RenderedTokenCounter,
    messages: list[dict[str, str]],
    *,
    context_window: int,
    output_tokens: int,
) -> PackedRequest:
    """Keep the system, evidence and current question intact on every pass."""

    started = time.perf_counter()
    target = desired_output(context_window, output_tokens)
    # Remove whole old turns first. Never expose an orphaned assistant turn.
    history = messages[1:-1][-MAX_HISTORY_MESSAGES:]
    while True:
        while history and history[0]["role"] != "user":
            history = history[1:]
        candidate = [messages[0], *history, messages[-1]]
        count = counter.count(candidate)
        available = context_window - count.tokens - TEMPLATE_MARGIN
        if available >= target or not history:
            break
        history = history[1:]
    if available < min(target, MIN_OUTPUT_TOKENS):
        raise PromptTooLong(
            "The question and required instructions exceed the model context window. "
            "Shorten the question or use a larger context."
        )
    return PackedRequest(
        candidate, count, min(target, available), context_window, len(history),
        round((time.perf_counter() - started) * 1000, 2),
    )


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def budget_prompt(
    history: list[Message],
    context: str,
    *,
    context_window: int,
    output_tokens: int,
) -> tuple[list[Message], str]:
    """Legacy estimates for callers without rendered messages or a server."""
    usable = max(512, int(context_window) - max(128, int(output_tokens)) - 512)
    history_budget = max(256, int(usable * 0.35))
    context_budget = max(256, usable - history_budget)

    first_user = next((message for message in history if message.role == "user"), None)
    selected_reversed: list[Message] = []
    first_cost = estimate_tokens(first_user.content) + 8 if first_user else 0
    spent = first_cost if first_cost <= history_budget else 0
    for message in reversed(history):
        if first_user is message:
            continue
        cost = estimate_tokens(message.content) + 8
        if spent + cost > history_budget:
            break
        selected_reversed.append(message)
        spent += cost

    selected = list(reversed(selected_reversed))
    if first_user is not None and first_user not in selected and first_cost <= history_budget:
        selected.insert(0, first_user)

    return selected, context if estimate_tokens(context) <= context_budget else ""
