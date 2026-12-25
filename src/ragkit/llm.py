"""Any OpenAI-compatible endpoint: vLLM, Ollama or a hosted API."""

import base64
import time

import httpx

from .errors import ProviderError, RateLimitError
from .trace import current


class LLM:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        retries: int = 2,
        timeout: float = 120,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.retries, self.timeout = retries, timeout

    def complete(self, system: str, user: str) -> str:
        return self._chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}]
        )

    def see(self, prompt: str, image: bytes, mime: str) -> str:
        url = f"data:{mime};base64,{base64.b64encode(image).decode()}"
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": url}},
        ]
        return self._chat([{"role": "user", "content": content}])

    def _chat(self, messages: list[dict]) -> str:
        for attempt in range(self.retries + 1):
            wait = 2**attempt
            try:
                response = httpx.post(
                    self.url,
                    headers=self.headers,
                    timeout=self.timeout,
                    json={"model": self.model, "temperature": 0, "messages": messages},
                )
                response.raise_for_status()
                body = response.json()
                text = body["choices"][0]["message"]["content"].strip()
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                if status == 429:
                    failure = RateLimitError(f"{self.model}: rate limited")
                    after = error.response.headers.get("retry-after", "")
                    wait = int(after) if after.isdigit() else wait
                else:
                    failure = ProviderError(f"{self.model}: HTTP {status}", status >= 500)
            except httpx.TransportError as error:
                failure = ProviderError(f"{self.model}: {type(error).__name__}", True)
            except (KeyError, IndexError, ValueError, AttributeError) as error:
                failure = ProviderError(f"{self.model}: unexpected response")
                failure.__cause__ = error
            else:
                trace = current()
                trace.models.append(self.model)
                trace.tokens += (body.get("usage") or {}).get("total_tokens", 0)
                return text
            if not failure.retryable or attempt == self.retries:
                raise failure
            time.sleep(min(wait, 30))


class Fallback:
    """Use the second generator when the first is rate limited, down or timing out.

    After `failures` errors in a row the first one is skipped for `cooldown` seconds.
    """

    def __init__(self, primary, secondary, failures: int = 3, cooldown: float = 30):
        self.primary, self.secondary = primary, secondary
        self.failures, self.cooldown = failures, cooldown
        self.errors, self.open_until = 0, 0.0
        self.model = f"{primary.model}|{secondary.model}"

    def complete(self, system: str, user: str) -> str:
        if time.monotonic() >= self.open_until:
            try:
                reply = self.primary.complete(system, user)
            except ProviderError as error:
                if not error.retryable:
                    raise
                self.errors += 1
                if self.errors >= self.failures:
                    self.open_until = time.monotonic() + self.cooldown
            else:
                self.errors = 0
                return reply
        return self.secondary.complete(system, user)
