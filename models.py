from collections.abc import Callable, Sequence
import json
import time
from typing import Protocol

import requests

OLLAMA_URL = "http://127.0.0.1:11434"
LM_STUDIO_URL = "http://127.0.0.1:1234/v1"
GROQ_URL = "https://api.groq.com/openai/v1"
DEFAULT_CHAT_MODEL = "qwen3.5:4b"
DEFAULT_EMBED_MODEL = "qwen3-embedding:0.6b"
GROQ_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
LOCAL_CONTEXT_TOKENS = 16_384
EMBED_BATCH = 32
QUERY_INSTRUCTION = "Instruct: Given a question, retrieve document passages that answer it\nQuery: "


class ModelError(RuntimeError):
    pass


class ChatModel(Protocol):
    name: str
    remote: bool

    def complete(self, system: str, user: str, max_tokens: int) -> str: ...


def _same_model(wanted: str, installed: str) -> bool:
    return installed == wanted or (":" not in wanted and installed == f"{wanted}:latest")


class Ollama:
    def __init__(self, base_url: str = OLLAMA_URL):
        self.base_url = base_url.rstrip("/")

    def _post(self, path: str, payload: dict, timeout: float, stream: bool = False) -> requests.Response:
        try:
            return requests.post(
                f"{self.base_url}{path}", json=payload, timeout=(5, timeout), stream=stream, allow_redirects=False
            )
        except requests.Timeout as exc:
            raise ModelError("Ollama took too long to respond. Try again.") from exc
        except requests.RequestException as exc:
            raise ModelError("Ollama is not running. Open Ollama from the Start menu, then try again.") from exc

    @staticmethod
    def _check(response: requests.Response, model: str) -> None:
        if response.status_code == 404:
            raise ModelError(f"The model {model} is not downloaded yet. Use 'Download AI models' in the sidebar.")
        if response.status_code != 200:
            try:
                detail = response.json().get("error", "")
            except ValueError:
                detail = ""
            raise ModelError(f"Ollama could not run {model} (HTTP {response.status_code}). {detail}".strip())

    def installed_models(self) -> list[str] | None:
        """Return installed model names, or None when Ollama is not reachable."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=3, allow_redirects=False)
            response.raise_for_status()
            return [model["name"] for model in response.json().get("models", [])]
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
            return None

    @staticmethod
    def has_model(installed: Sequence[str], model: str) -> bool:
        return any(_same_model(model, name) for name in installed)

    def embed(self, model: str, texts: Sequence[str]) -> list[list[float]]:
        response = self._post("/api/embed", {"model": model, "input": list(texts), "truncate": True}, 600)
        self._check(response, model)
        try:
            vectors = response.json()["embeddings"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ModelError("Ollama sent an unexpected response while preparing meaning search.") from exc
        if len(vectors) != len(texts):
            raise ModelError("Ollama returned the wrong number of results while preparing meaning search.")
        return vectors

    def embed_query(self, model: str, question: str) -> list[float]:
        return self.embed(model, [QUERY_INSTRUCTION + question])[0]

    def pull(self, model: str, progress: Callable[[str, int, int], None]) -> None:
        response = self._post("/api/pull", {"model": model, "stream": True}, 120, stream=True)
        self._check(response, model)
        with response:
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    update = json.loads(line)
                except ValueError:
                    continue
                if update.get("error"):
                    raise ModelError(f"Ollama could not download {model}: {update['error']}")
                progress(str(update.get("status", "")), int(update.get("completed") or 0), int(update.get("total") or 0))
                if update.get("status") == "success":
                    return
        raise ModelError(f"The download of {model} stopped before it finished. Try again.")


class OllamaChat:
    remote = False

    def __init__(self, model: str, client: Ollama | None = None):
        self.model = model
        self.client = client or Ollama()
        self.name = f"ollama:{model}"

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "think": False,
            "options": {"num_ctx": LOCAL_CONTEXT_TOKENS, "num_predict": max_tokens, "temperature": 0.2},
        }
        response = self.client._post("/api/chat", payload, 900)
        if response.status_code == 400 and "think" in response.text.lower():
            payload = {key: value for key, value in payload.items() if key != "think"}
            response = self.client._post("/api/chat", payload, 900)
        self.client._check(response, self.model)
        try:
            answer = response.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ModelError("Ollama sent an unexpected response. Try again.") from exc
        if not isinstance(answer, str) or not answer.strip():
            raise ModelError("The local model returned no answer. Try a more specific question.")
        return answer.strip()


class OpenAICompatibleChat:
    """Chat through an OpenAI-compatible endpoint, used for Groq (online) and LM Studio (this PC)."""

    def __init__(self, label: str, base_url: str, model: str, key: str = "", remote: bool = False):
        self.label = label
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.key = key
        self.remote = remote
        self.name = f"{label.lower().replace(' ', '-')}:{model}"

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        payload: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.2,
            "max_completion_tokens" if self.remote else "max_tokens": max_tokens,
        }
        if self.model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        for attempt in range(4):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=(10, 120 if self.remote else 900),
                    allow_redirects=False,
                )
            except requests.Timeout as exc:
                raise ModelError(f"{self.label} timed out. Try again in a moment.") from exc
            except requests.RequestException as exc:
                hint = "Check the internet connection" if self.remote else f"Start the {self.label} server"
                raise ModelError(f"Could not reach {self.label}. {hint} and try again.") from exc
            if response.status_code != 429:
                break
            try:
                wait = float(response.headers.get("retry-after", ""))
            except ValueError:
                wait = 0
            if attempt == 3 or not 0 < wait <= 60:
                raise ModelError(f"{self.label}'s usage limit was reached. Wait a while or use a model on this PC.")
            time.sleep(wait)
        if response.status_code == 401:
            raise ModelError(f"{self.label} rejected the API key. Check the key and try again.")
        if response.status_code == 413:
            raise ModelError(f"The request was too large for {self.label}. Ask a narrower question.")
        if response.status_code != 200:
            raise ModelError(f"{self.label} could not answer (HTTP {response.status_code}).")
        try:
            choice = response.json()["choices"][0]
            answer = choice["message"]["content"]
            finish_reason = choice.get("finish_reason")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ModelError(f"{self.label} sent an unexpected response. Try again.") from exc
        if not isinstance(answer, str) or not answer.strip():
            if finish_reason == "length":
                raise ModelError(f"{self.label} ran out of room for its answer. Ask a narrower question.")
            raise ModelError(f"{self.label} returned no answer. Try a more specific question.")
        return answer.strip()


def groq_chat(key: str, model: str) -> OpenAICompatibleChat:
    return OpenAICompatibleChat("Groq", GROQ_URL, model, key, remote=True)


def lm_studio_chat(model: str, base_url: str = LM_STUDIO_URL) -> OpenAICompatibleChat:
    return OpenAICompatibleChat("LM Studio", base_url, model)
