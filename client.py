"""API client for communicating with AI model servers.

All streaming goes through one pipeline:

    HTTP bytes -> _iter_lines -> iter_openai_events / iter_ollama_events
               -> ("reasoning" | "content", text) events
               -> wrap_think -> text with <think>...</think> around reasoning

The rest of the app (think_parser.py) consumes the <think>-tagged text.
"""
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncGenerator, AsyncIterator, Dict, Optional, Tuple
import httpx
import json
import re
import time


# One timeout policy for every request. `read` is the max gap between bytes,
# so it must cover long prompt prefill on big models before the first token.
DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)
# Request attempts when the server rejects optional fields one at a time.
MAX_ATTEMPTS = 4

REASONING = "reasoning"
CONTENT = "content"

# Reasoning effort. "off"/"on" only switch thinking; the graded levels are
# sent as `reasoning_effort`, in vLLM's order (it accepts all six). Model
# templates accept their own subsets (e.g. Qwen4: low/high/xhigh, gpt-oss:
# low/medium/high), so a rejected level falls back to the nearest one the
# server lists — see _effort_retry.
EFFORT_LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")
EFFORT_CHOICES = ("off", "on") + EFFORT_LEVELS
# Ollama's `think` only takes low/medium/high as strings.
_OLLAMA_EFFORT = {"minimal": "low", "xhigh": "high", "max": "high"}


def nearest_effort(level: str, allowed) -> Optional[str]:
    """Closest level in `allowed` to `level`; ties go to the higher one."""
    want = EFFORT_LEVELS.index(level)
    options = [EFFORT_LEVELS.index(a) for a in allowed if a in EFFORT_LEVELS]
    if not options:
        return None
    return EFFORT_LEVELS[min(options, key=lambda i: (abs(i - want), -i))]


def _allowed_efforts(body: str) -> list:
    """Levels named after 'expected' in an error, e.g. Qwen4's
    'unsupported ... reasoning_effort "medium"; expected xhigh, high, low, or off'."""
    lower = body.lower()
    at = lower.find("expected")
    if at < 0:
        return []
    return [w for w in re.findall(r"[a-z]+", lower[at:]) if w in EFFORT_LEVELS]


class ModelServerError(Exception):
    """The model server returned an error (HTTP status or in-stream error)."""

    def __init__(self, message: str, status: Optional[int] = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


@dataclass
class ChatMetrics:
    """Metrics extracted from an API response."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_eval_duration_ns: int = 0   # Ollama-specific prefill timing
    eval_duration_ns: int = 0          # Ollama-specific decode timing
    ttft: float = 0.0                  # Time to first token of any kind (seconds)


@asynccontextmanager
async def _http_session(http_client: Optional[httpx.AsyncClient]):
    """Yield an httpx.AsyncClient: the caller-provided one, or a one-shot.

    When the caller supplies a client, we must NOT close it (connection pool
    must survive across requests). When we create our own, close it on exit.
    """
    if http_client is not None:
        yield http_client
    else:
        async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT) as client:
            yield client


# --------------------------------------------------------------------- #
# Error helpers
# --------------------------------------------------------------------- #
def _error_text(err) -> str:
    """Pull a readable message out of an error payload (str or dict)."""
    if isinstance(err, dict):
        return str(err.get("message") or err.get("error") or err.get("detail") or err)
    return str(err)


def _http_error(status: int, body: str) -> ModelServerError:
    """Build a ModelServerError from an HTTP error response body."""
    detail = body.strip()
    try:
        data = json.loads(body)
        if isinstance(data, dict):
            detail = _error_text(data.get("error") or data.get("detail") or data.get("message") or data)
    except (json.JSONDecodeError, ValueError):
        pass
    if len(detail) > 300:
        detail = detail[:300] + "..."
    return ModelServerError(f"HTTP {status}: {detail or 'no details'}", status=status, body=body)


# --------------------------------------------------------------------- #
# Stream parsing (pure: takes an async byte iterator, testable offline)
# --------------------------------------------------------------------- #
async def _iter_lines(byte_iter: AsyncIterator[bytes]) -> AsyncGenerator[str, None]:
    """Split a byte stream into decoded, stripped lines (incl. a trailing partial)."""
    buffer = b""
    async for chunk in byte_iter:
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            yield line.decode("utf-8", errors="ignore").strip()
    if buffer.strip():
        yield buffer.decode("utf-8", errors="ignore").strip()


def _mark_first_token(metrics: ChatMetrics, request_start: float) -> None:
    if metrics.ttft == 0.0:
        metrics.ttft = max(time.monotonic() - request_start, 1e-6)


async def iter_openai_events(
    byte_iter: AsyncIterator[bytes], metrics: ChatMetrics, request_start: float
) -> AsyncGenerator[Tuple[str, str], None]:
    """Parse an OpenAI-compatible SSE stream into (kind, text) events."""
    async for line in _iter_lines(byte_iter):
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        if chunk.get("error"):
            raise ModelServerError(_error_text(chunk["error"]))

        # Final usage chunk (stream_options.include_usage) has no choices
        usage = chunk.get("usage")
        if usage:
            metrics.prompt_tokens = usage.get("prompt_tokens") or 0
            metrics.completion_tokens = usage.get("completion_tokens") or 0

        choices = chunk.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            continue
        delta = choices[0].get("delta") or {}

        # Reasoning arrives as `reasoning_content` (vLLM --reasoning-parser,
        # HF-style) or `reasoning` (NVIDIA/TensorRT-LLM serving).
        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
        if reasoning:
            _mark_first_token(metrics, request_start)
            yield REASONING, reasoning

        content = delta.get("content") or ""
        if content:
            _mark_first_token(metrics, request_start)
            yield CONTENT, content


async def iter_ollama_events(
    byte_iter: AsyncIterator[bytes], metrics: ChatMetrics, request_start: float
) -> AsyncGenerator[Tuple[str, str], None]:
    """Parse an Ollama NDJSON stream into (kind, text) events."""
    async for line in _iter_lines(byte_iter):
        if not line:
            continue
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        if chunk.get("error"):
            raise ModelServerError(_error_text(chunk["error"]))

        msg = chunk.get("message") or {}
        thinking = msg.get("thinking") or ""
        if thinking:
            _mark_first_token(metrics, request_start)
            yield REASONING, thinking
        content = msg.get("content") or ""
        if content:
            _mark_first_token(metrics, request_start)
            yield CONTENT, content

        if chunk.get("done"):
            metrics.completion_tokens = chunk.get("eval_count") or 0
            metrics.prompt_tokens = chunk.get("prompt_eval_count") or 0
            metrics.eval_duration_ns = chunk.get("eval_duration") or 0
            metrics.prompt_eval_duration_ns = chunk.get("prompt_eval_duration") or 0
            return


async def wrap_think(events: AsyncIterator[Tuple[str, str]]) -> AsyncGenerator[str, None]:
    """Turn (kind, text) events into text with <think>...</think> around reasoning."""
    thinking_active = False
    async for kind, text in events:
        if kind == REASONING:
            if not thinking_active:
                thinking_active = True
                yield "<think>"
            yield text
        else:
            if thinking_active:
                thinking_active = False
                yield "</think>"
            yield text
    if thinking_active:
        yield "</think>"


def _parse_tool_args(args_raw) -> Tuple[dict, bool]:
    """Normalize tool-call arguments to a dict. Returns (args, malformed)."""
    if isinstance(args_raw, dict):
        return args_raw, False
    if args_raw is None:
        return {}, False
    if isinstance(args_raw, str):
        try:
            args = json.loads(args_raw)
        except Exception:
            return {}, True
        return (args, False) if isinstance(args, dict) else ({}, True)
    return {}, True


def _normalize_tool_calls(raw_calls: list) -> list:
    """Normalize server tool_calls to [{id, name, arguments, malformed_args}]."""
    normalized = []
    for i, tc in enumerate(raw_calls or []):
        fn = tc.get("function") or {}
        args, malformed = _parse_tool_args(fn.get("arguments"))
        normalized.append({
            "id": tc.get("id") or f"call_{i}",
            "name": fn.get("name") or "",
            "arguments": args,
            "malformed_args": malformed,
        })
    return normalized


def to_ollama_messages(messages: list) -> list:
    """Convert OpenAI-style multimodal content (a list of text / image_url
    parts) to Ollama's shape: text in `content`, base64 images in `images`.
    Messages with plain string content pass through unchanged."""
    out = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            out.append(msg)
            continue
        texts, images = [], []
        for part in content:
            if part.get("type") == "text":
                texts.append(part.get("text", ""))
            elif part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url", "")
                images.append(url.split(",", 1)[1] if url.startswith("data:") else url)
        new = {**msg, "content": "\n".join(texts)}
        if images:
            new["images"] = images
        out.append(new)
    return out


class ModelClient:
    """Client for interacting with AI model servers."""

    def __init__(self, server: Dict, model: str):
        self.server = server
        self.model = model
        self.url = server["url"]
        self.server_type = server["type"]
        self.last_metrics: ChatMetrics = ChatMetrics()  # populated by chat_stream
        # Requested effort level -> level this server accepted (None: it takes
        # no level, just thinking on). Learned from rejections, so only the
        # first request at an unsupported level costs a retry.
        self._effort_fallback: Dict[str, Optional[str]] = {}

    def effective_effort(self, effort: Optional[str]) -> Optional[str]:
        """The level actually sent for `effort` (None: no level is sent)."""
        if effort not in EFFORT_LEVELS:
            return None
        return self._effort_fallback.get(effort, effort)

    @staticmethod
    def _resolve_thinking(enable_thinking: Optional[bool],
                          effort: Optional[str]) -> Optional[bool]:
        if effort is None:
            return enable_thinking
        return effort != "off"

    # ----------------------------------------------------------------- #
    # Streaming core
    # ----------------------------------------------------------------- #
    @staticmethod
    def _build_messages(message: Optional[str], history: Optional[list]) -> list:
        messages = list(history or [])
        if message:
            messages.append({"role": "user", "content": message})
        return messages

    def _apply_effort(self, payload: dict, enable_thinking: Optional[bool],
                      effort: Optional[str]) -> None:
        """Put the thinking switch / effort level into a request payload.

        `effort` (one of EFFORT_CHOICES) overrides `enable_thinking`.
        """
        thinking = self._resolve_thinking(enable_thinking, effort)
        if thinking is None:
            return
        level = self.effective_effort(effort) if thinking else None
        if self.server_type == "openai":
            # Thinking switch for templates that have one. Unused kwargs are
            # ignored, so set every known spelling:
            #   enable_thinking — Qwen3/3.5/4, GLM, Nemotron, Hunyuan
            #   thinking        — DeepSeek V3.1+, Kimi, Granite
            kwargs = {"enable_thinking": thinking, "thinking": thinking}
            payload["chat_template_kwargs"] = kwargs
            # Graded effort: vLLM's `reasoning_effort` (also forwarded to the
            # template), and the template kwarg for servers such as llama.cpp
            # that only pass kwargs through.
            if level:
                payload["reasoning_effort"] = level
                kwargs["reasoning_effort"] = level
        else:
            # Ollama's switch is the top-level `think` field: a bool, or
            # "low"/"medium"/"high" for models with effort levels (gpt-oss).
            payload["think"] = _OLLAMA_EFFORT.get(level, level) if level else bool(thinking)

    def _effort_retry(self, p: dict, body: str, effort: Optional[str]) -> bool:
        """The server rejected a thinking/effort field: fix or strip it in
        payload `p` and return True to retry. A rejected level falls back to
        the nearest one the error lists (or none), remembered for later."""
        if self.server_type == "openai":
            kwargs = p.get("chat_template_kwargs") or {}
            if "reasoning_effort" in p and "reasoning_effort" in body:
                current = p["reasoning_effort"]
                allowed = _allowed_efforts(body)
                new = nearest_effort(current, allowed) if current not in allowed else None
                self._effort_fallback[effort] = new
                if new:
                    p["reasoning_effort"] = kwargs["reasoning_effort"] = new
                else:
                    p.pop("reasoning_effort")
                    kwargs.pop("reasoning_effort", None)
                return True
            if "chat_template_kwargs" in p and "chat_template_kwargs" in body:
                p.pop("chat_template_kwargs")
                return True
            return False
        if "think" in p and "think" in body.lower():
            if isinstance(p["think"], str):
                # No effort levels for this model: plain thinking on
                self._effort_fallback[effort] = None
                p["think"] = True
            else:
                # Non-thinking models reject `think` ("... does not support thinking")
                p.pop("think")
            return True
        return False

    def _build_request(self, messages: list, enable_thinking: Optional[bool],
                       max_tokens: Optional[int], effort: Optional[str] = None):
        """Return (url, payload, parser, retry_rule) for this server type.

        retry_rule(payload, error_body) -> bool: if the server rejected an
        optional field, fix or strip it in payload and return True to retry.
        Only fields the error names are touched — a 404 is usually an unknown
        model and must surface, not be retried.
        """
        if self.server_type == "openai":
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens
            url, parser = f"{self.url}/v1/chat/completions", iter_openai_events
        else:
            payload = {"model": self.model, "messages": to_ollama_messages(messages),
                       "stream": True}
            if max_tokens is not None:
                payload["options"] = {"num_predict": max_tokens}
            url, parser = f"{self.url}/api/chat", iter_ollama_events
        self._apply_effort(payload, enable_thinking, effort)

        def retry_rule(p: dict, body: str) -> bool:
            if "stream_options" in p and "stream_options" in body:
                p.pop("stream_options")
                return True
            return self._effort_retry(p, body, effort)

        return url, payload, parser, retry_rule

    def effort_body(self, effort: Optional[str]) -> dict:
        """Request-body fields for `effort` (after any learned fallback), for
        callers that build their own requests (e.g. DeepSWE's agent harness)."""
        body: dict = {}
        self._apply_effort(body, None, effort)
        return body

    async def probe_effort(self, effort: Optional[str],
                           http_client: Optional[httpx.AsyncClient] = None) -> Optional[str]:
        """Send a 1-token request so a rejected level is learned up front.
        For callers that can't retry themselves (e.g. an external agent
        harness). Returns the level the server accepts (None: no level)."""
        if effort in EFFORT_LEVELS and effort not in self._effort_fallback:
            await self.chat_with_metrics("hi", max_tokens=1, effort=effort,
                                         http_client=http_client)
            self._effort_fallback.setdefault(effort, effort)   # accepted as-is
        return self.effective_effort(effort)

    async def _stream_events(
        self, messages: list, metrics: ChatMetrics,
        enable_thinking: Optional[bool] = None,
        max_tokens: Optional[int] = None,
        http_client: Optional[httpx.AsyncClient] = None,
        effort: Optional[str] = None,
    ) -> AsyncGenerator[Tuple[str, str], None]:
        """Stream (kind, text) events. Raises ModelServerError / httpx errors.

        Retries only when the server rejected an optional field before
        streaming began (a few times: e.g. effort level, then thinking
        switch). Network errors are never retried.
        """
        url, payload, parser, retry_rule = self._build_request(
            messages, enable_thinking, max_tokens, effort)
        request_start = time.monotonic()

        async with _http_session(http_client) as client:
            for attempt in range(MAX_ATTEMPTS):
                async with client.stream("POST", url, json=payload, timeout=DEFAULT_TIMEOUT) as response:
                    if response.status_code >= 400:
                        body = (await response.aread()).decode("utf-8", errors="ignore")
                        if attempt < MAX_ATTEMPTS - 1 and response.status_code < 500 and retry_rule(payload, body):
                            continue
                        raise _http_error(response.status_code, body)
                    async for event in parser(response.aiter_bytes(), metrics, request_start):
                        yield event
                    return

    async def chat_stream(
        self, message: Optional[str], history: Optional[list] = None,
        enable_thinking: Optional[bool] = None, effort: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream a reply as text, with reasoning wrapped in <think> tags.

        Populates self.last_metrics as the stream progresses.
        """
        self.last_metrics = ChatMetrics()
        events = self._stream_events(
            self._build_messages(message, history), self.last_metrics,
            enable_thinking=enable_thinking, effort=effort,
        )
        async for text in wrap_think(events):
            yield text

    async def chat(
        self, message: Optional[str], history: Optional[list] = None,
        enable_thinking: Optional[bool] = None, effort: Optional[str] = None,
    ) -> str:
        """Send a chat message and return the full response."""
        parts = []
        async for chunk in self.chat_stream(message, history, enable_thinking, effort=effort):
            parts.append(chunk)
        return "".join(parts)

    async def chat_with_metrics(
        self, message: Optional[str], history: Optional[list] = None,
        max_tokens: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
        http_client: Optional[httpx.AsyncClient] = None,
        effort: Optional[str] = None,
    ) -> Tuple[str, ChatMetrics]:
        """Send a chat message and return the full response with API metrics.

        Streams internally to capture TTFT; token counts come from the API
        (OpenAI usage / Ollama eval_count) and stay 0 when not reported.
        Safe for concurrent use: metrics are per call, not self.last_metrics.

        If `http_client` is provided, it is reused (keepalive / connection
        pool preserved across calls). Otherwise a one-shot client is created.
        """
        metrics = ChatMetrics()
        events = self._stream_events(
            self._build_messages(message, history), metrics,
            enable_thinking=enable_thinking, max_tokens=max_tokens,
            http_client=http_client, effort=effort,
        )
        parts = []
        async for text in wrap_think(events):
            parts.append(text)
        return "".join(parts), metrics

    # ----------------------------------------------------------------- #
    # Tool calling (non-streaming) — supports agentic loops
    # ----------------------------------------------------------------- #
    def make_assistant_tool_msg(self, content: str, tool_calls: list) -> dict:
        """Build an assistant message containing tool_calls in server-native format.

        ``tool_calls`` is the normalized list returned by ``chat_with_tools``:
        ``[{"id": str, "name": str, "arguments": dict}, ...]``.
        """
        if self.server_type == "openai":
            return {
                "role": "assistant",
                "content": content or "",
                "tool_calls": [
                    {
                        "id": tc.get("id") or f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc.get("arguments") or {}),
                        },
                    }
                    for i, tc in enumerate(tool_calls)
                ],
            }
        # Ollama
        return {
            "role": "assistant",
            "content": content or "",
            "tool_calls": [
                {"function": {"name": tc["name"], "arguments": tc.get("arguments") or {}}}
                for tc in tool_calls
            ],
        }

    def make_tool_result_msg(self, tool_call_id: str, result: str) -> dict:
        """Build a tool-result message in server-native format."""
        if self.server_type == "openai":
            return {
                "role": "tool",
                "tool_call_id": tool_call_id or "call_0",
                "content": str(result),
            }
        return {"role": "tool", "content": str(result)}

    async def chat_with_tools(
        self,
        messages: list,
        tools: list,
        max_tokens: Optional[int] = None,
        http_client: Optional[httpx.AsyncClient] = None,
        effort: Optional[str] = None,
    ) -> Tuple[str, list, ChatMetrics]:
        """Non-streaming chat with tool support.

        Returns ``(content, tool_calls, metrics)``. ``tool_calls`` is normalized to
        ``[{"id": str, "name": str, "arguments": dict}, ...]`` regardless of server.
        ``content`` may be empty when the assistant only emits tool calls.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
        }
        if self.server_type == "openai":
            url = f"{self.url}/v1/chat/completions"
            payload["tool_choice"] = "auto"
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens
        else:
            url = f"{self.url}/api/chat"
            if max_tokens is not None:
                payload["options"] = {"num_predict": max_tokens}

        self._apply_effort(payload, None, effort)

        request_start = time.monotonic()
        async with _http_session(http_client) as client:
            for attempt in range(MAX_ATTEMPTS):
                r = await client.post(url, json=payload, timeout=DEFAULT_TIMEOUT)
                if r.status_code >= 400:
                    if (attempt < MAX_ATTEMPTS - 1 and r.status_code < 500
                            and self._effort_retry(payload, r.text, effort)):
                        continue
                    raise _http_error(r.status_code, r.text)
                break
            body = r.json()

        metrics = ChatMetrics()
        metrics.ttft = time.monotonic() - request_start  # non-streaming → TTFT == full

        if self.server_type == "openai":
            usage = body.get("usage") or {}
            metrics.prompt_tokens = usage.get("prompt_tokens") or 0
            metrics.completion_tokens = usage.get("completion_tokens") or 0
            msg = (body.get("choices") or [{}])[0].get("message") or {}
        else:
            if body.get("error"):
                raise ModelServerError(_error_text(body["error"]))
            metrics.completion_tokens = body.get("eval_count") or 0
            metrics.prompt_tokens = body.get("prompt_eval_count") or 0
            metrics.eval_duration_ns = body.get("eval_duration") or 0
            metrics.prompt_eval_duration_ns = body.get("prompt_eval_duration") or 0
            msg = body.get("message") or {}

        content = msg.get("content") or ""
        return content, _normalize_tool_calls(msg.get("tool_calls")), metrics
