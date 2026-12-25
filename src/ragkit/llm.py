"""Any OpenAI-compatible endpoint: vLLM, Ollama or a hosted API."""

import httpx


class LLM:
    def __init__(self, base_url: str, model: str, api_key: str = ""):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def complete(self, system: str, user: str) -> str:
        response = httpx.post(
            self.url,
            headers=self.headers,
            timeout=60,
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
