"""One interface over DigitalOcean Serverless Inference.

DigitalOcean exposes OpenAI-compatible endpoints. Most text models accept
/chat/completions, but some (e.g. newer OpenAI models) accept prompts only through
/responses. The adapter hides that difference: it uses the API configured for a
model, or detects it on the first call and remembers the result.
"""

import asyncio
import re
import time
from dataclasses import asdict, dataclass

import httpx

from .config import ModelInfo, Settings


@dataclass
class ModelResult:
    """Outcome of one model call, successful or not."""

    model: str
    ok: bool
    text: str = ""
    error: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None   # None when prices are not configured for this model
    served_by: str = ""             # model that actually answered (differs for the router)
    api: str = ""                   # which endpoint was used
    truncated: bool = False         # the answer hit the token limit and is cut off
    finish_reason: str = ""         # raw stop reason reported by the API
    note: str = ""                  # e.g. answered on a retry with low reasoning effort

    def to_dict(self) -> dict:
        """Serialise for JSON responses and storage."""
        return asdict(self)


@dataclass
class Parsed:
    """The fields we read from either API's response."""

    text: str
    input_tokens: int
    output_tokens: int
    served_by: str
    finish_reason: str
    truncated: bool


def estimate_cost(info: ModelInfo | None, input_tokens: int, output_tokens: int) -> float | None:
    """USD cost from per-1M-token prices; None if either price is unknown."""
    if info is None or info.input_price is None or info.output_price is None:
        return None
    return round(input_tokens / 1e6 * info.input_price + output_tokens / 1e6 * info.output_price, 6)


def _parse_chat(data: dict) -> Parsed:
    """Read a /chat/completions response."""
    choice = data["choices"][0]
    usage = data.get("usage") or {}
    reason = choice.get("finish_reason") or ""
    return Parsed(
        text=choice["message"].get("content") or "",
        input_tokens=usage.get("prompt_tokens", 0),
        output_tokens=usage.get("completion_tokens", 0),
        served_by=data.get("model", ""),
        finish_reason=reason,
        truncated=reason == "length",
    )


def _parse_responses(data: dict) -> Parsed:
    """Read a /responses response."""
    text = data.get("output_text") or ""
    if not text:  # assemble from output items when the convenience field is absent
        parts = []
        for item in data.get("output", []):
            for content in item.get("content", []) or []:
                if content.get("type") in ("output_text", "text"):
                    parts.append(content.get("text", ""))
        text = "".join(parts)
    usage = data.get("usage") or {}
    reason = (data.get("incomplete_details") or {}).get("reason") or data.get("status") or ""
    return Parsed(
        text=text,
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        served_by=data.get("model", ""),
        finish_reason=reason,
        truncated=reason == "max_output_tokens",
    )


# The chat endpoint's rejection must point at the Responses API, not just mention "response"
_RESPONSES_HINT = re.compile(r"responses[ _-]?api|/v1/responses|/responses\b|use (the )?responses", re.IGNORECASE)


def _looks_like_responses_only(status: int, body: str) -> bool:
    """The chat endpoint rejected the model and told us to use the Responses API."""
    return status in (400, 404, 422) and bool(_RESPONSES_HINT.search(body))


# Temporary errors worth one retry: rate limited, or the platform is overloaded or restarting
TRANSIENT_STATUS = {429, 500, 502, 503, 504, 529}


def _rejects_temperature(status: int, body: str) -> bool:
    """The model refused our temperature (e.g. "temperature must be 1 for this model")."""
    return status in (400, 422) and "temperature" in body.lower()


class InferenceClient:
    """Async client for DigitalOcean Serverless Inference."""

    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None):
        self.settings = settings
        self.catalog = {m.id: m for m in settings.models}
        # Remember which API each model needs after the first detection
        self.api_cache: dict[str, str] = {m.id: m.api for m in settings.models if m.api != "auto"}
        # Models found to reject a custom temperature; called with the provider default afterwards
        self.no_temperature: set[str] = {m.id for m in settings.models if m.reasoning}
        # Models the account or key cannot use, learned from 403/404 replies: model -> short reason
        self.unavailable: dict[str, str] = {}
        self.http = http or httpx.AsyncClient(
            base_url=settings.base_url,
            timeout=settings.request_timeout_s,
            headers={"Authorization": f"Bearer {settings.api_key}"},
        )

    async def list_models(self) -> list[str]:
        """Model ids the account can call, via the OpenAI-compatible /models endpoint."""
        resp = await self.http.get("/models")
        resp.raise_for_status()
        return sorted(m["id"] for m in resp.json().get("data", []))

    async def check_access(self, models: list[str], concurrency: int = 8) -> dict[str, str]:
        """Find models this account or key cannot use, before anyone picks them.

        One tiny request per model (1 output token). Refused requests (403/404) are free and are
        recorded in `unavailable`; any other reply means the model is reachable.
        """
        sem = asyncio.Semaphore(concurrency)

        async def probe(model: str) -> None:
            async with sem:
                try:
                    resp = await self.http.post("/chat/completions", json={
                        "model": model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1})
                except httpx.HTTPError:
                    return  # network trouble says nothing about access
                self._record_access(model, resp)

        await asyncio.gather(*(probe(m) for m in models))
        return dict(self.unavailable)

    def _record_access(self, model: str, resp: httpx.Response) -> None:
        """Remember 403/404 replies as unavailable (with a short reason); forget them on success."""
        if resp.status_code in (403, 404):
            body = resp.text.lower()
            self.unavailable[model] = ("not available on your plan" if "subscription tier" in body
                                       else "not allowed for this access key" if "not authorized" in body
                                       else "not available")
        elif resp.status_code < 400:
            self.unavailable.pop(model, None)

    async def _call_chat(self, model: str, messages: list[dict], max_tokens: int, temperature: float | None,
                         effort: str | None = None):
        """POST /chat/completions (temperature omitted when None; reasoning effort only when given)."""
        payload = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if temperature is not None:
            payload["temperature"] = temperature
        if effort:
            payload["reasoning_effort"] = effort
        return await self.http.post("/chat/completions", json=payload)

    async def _call_responses(self, model: str, messages: list[dict], max_tokens: int, effort: str | None = None):
        """POST /responses (temperature omitted: not all reasoning models accept it)."""
        payload = {"model": model, "input": messages, "max_output_tokens": max_tokens}
        if effort:
            payload["reasoning"] = {"effort": effort}
        return await self.http.post("/responses", json=payload)

    async def complete(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> ModelResult:
        """Run one prompt on one model; never raises, failures come back as ok=False."""
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        info = self.catalog.get(model)
        if info and info.reasoning:
            # Reasoning tokens count against the output limit; a small limit can leave no visible answer
            max_tokens = max(max_tokens, self.settings.reasoning_min_tokens)
        if model in self.no_temperature:
            temperature = None
        start = time.perf_counter()
        api = self.api_cache.get(model, "chat")
        try:
            for attempt in (1, 2):
                if api == "chat":
                    resp = await self._call_chat(model, messages, max_tokens, temperature)
                    if temperature is not None and _rejects_temperature(resp.status_code, resp.text):
                        self.no_temperature.add(model)  # retry once with the provider default, then remember
                        temperature = None
                        start = time.perf_counter()
                        resp = await self._call_chat(model, messages, max_tokens, None)
                    if _looks_like_responses_only(resp.status_code, resp.text):
                        api = "responses"  # fall back once, then remember
                        start = time.perf_counter()  # latency measures the real call, not the rejected probe
                        resp = await self._call_responses(model, messages, max_tokens)
                else:
                    resp = await self._call_responses(model, messages, max_tokens)
                if attempt == 1 and resp.status_code in TRANSIENT_STATUS:
                    await asyncio.sleep(self.settings.retry_delay_s)  # one retry for overload / rate limits
                    start = time.perf_counter()
                    continue
                break

            latency = (time.perf_counter() - start) * 1000
            self._record_access(model, resp)
            if resp.status_code >= 400:
                return ModelResult(model=model, ok=False, error=f"HTTP {resp.status_code}: {resp.text[:300]}",
                                   latency_ms=round(latency, 1), api=api)

            self.api_cache[model] = api
            parse = _parse_chat if api == "chat" else _parse_responses
            p = parse(resp.json())
            # Tokens are billed even when no visible answer comes back, so cost is always computed
            cost = estimate_cost(self.catalog.get(p.served_by) or info, p.input_tokens, p.output_tokens)
            tin, tout, note = p.input_tokens, p.output_tokens, ""

            if not p.text.strip() and p.truncated:
                # A reasoning model spent the whole budget thinking (seen on ambiguous prompts). Retry once
                # with low reasoning effort; both attempts are billed, so tokens, cost and time include both.
                retry = await (self._call_chat(model, messages, max_tokens, temperature, effort="low")
                               if api == "chat" else self._call_responses(model, messages, max_tokens, effort="low"))
                latency = (time.perf_counter() - start) * 1000
                if retry.status_code < 400:
                    p = parse(retry.json())
                    cost2 = estimate_cost(self.catalog.get(p.served_by) or info, p.input_tokens, p.output_tokens)
                    cost = None if cost is None or cost2 is None else round(cost + cost2, 6)
                    tin, tout = tin + p.input_tokens, tout + p.output_tokens
                    note = (f"answered on a retry with low reasoning effort: the first attempt spent all "
                            f"{max_tokens:,} tokens thinking")

            if not p.text.strip():
                why = (f"no answer: the model spent its whole length limit ({max_tokens:,} tokens) on hidden "
                       "reasoning" + (", also on a retry with low reasoning effort" if note else "")
                       if p.truncated else "empty answer")
                return ModelResult(model=model, ok=False, error=why, latency_ms=round(latency, 1),
                                   input_tokens=tin, output_tokens=tout, cost_usd=cost,
                                   served_by=p.served_by or model, api=api,
                                   truncated=False, finish_reason=p.finish_reason)
            return ModelResult(
                model=model, ok=True, text=p.text, latency_ms=round(latency, 1),
                input_tokens=tin, output_tokens=tout, cost_usd=cost,
                served_by=p.served_by or model, api=api,
                truncated=p.truncated, finish_reason=p.finish_reason, note=note,
            )
        except httpx.TimeoutException:
            latency = (time.perf_counter() - start) * 1000
            return ModelResult(model=model, ok=False, api=api, latency_ms=round(latency, 1),
                               error=f"timed out after {self.settings.request_timeout_s:.0f} s with no answer "
                                     "(slow model or long answer; REQUEST_TIMEOUT_S sets the limit)")
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            latency = (time.perf_counter() - start) * 1000
            return ModelResult(model=model, ok=False, error=f"{type(exc).__name__}: {exc}",
                               latency_ms=round(latency, 1), api=api)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embeddings via the OpenAI-compatible /embeddings endpoint."""
        resp = await self.http.post("/embeddings", json={"model": self.settings.embedding_model, "input": texts})
        resp.raise_for_status()
        return [d["embedding"] for d in resp.json()["data"]]

    async def aclose(self) -> None:
        """Release the HTTP connection pool."""
        await self.http.aclose()
