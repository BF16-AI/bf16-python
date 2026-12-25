"""Official zero-dependency Python SDK for bf16.ai (https://bf16.ai).

Uncensored 1M-context open-weight LLM inference API (DeepSeek V4.1 Flash,
Qwen4 35B-A3B, GLM-5.3, GLM-5.3 Flash, GLM-5.4, Kimi K3.1 Pro) with automatic
prompt caching, strict Zero Data Retention (ZDR), and server-driven manifest discovery
via ``GET /v1/cli-manifest.json``.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

__version__ = "0.2.2"

DEFAULT_BASE_URL = "https://api.bf16.ai/v1"
ANTHROPIC_BASE_URL = "https://api.bf16.ai"
MANIFEST_TIMEOUT = 3.0
MANIFEST_CACHE_TTL = 300.0

MODEL_GLM_53 = "zai-org/glm-5.3-uncensored"
MODEL_GLM_53_FLASH = "zai-org/glm-5.3-flash-uncensored"
# Text and image input; slower output than GLM-5.3.
MODEL_GLM_54 = "zai-org/glm-5.4-uncensored"
MODEL_DEEPSEEK_V41_FLASH = "deepseek/deepseek-v4.1-flash-uncensored"
MODEL_DEEPSEEK_V41_FLASH_1214 = "deepseek/deepseek-v4.1-flash-1214-uncensored"
MODEL_DEEPSEEK_V41_FLASH_FAST = "deepseek/deepseek-v4.1-flash-uncensored-fast"
MODEL_DEEPSEEK_V41_FLASH_1214_FAST = "deepseek/deepseek-v4.1-flash-1214-uncensored-fast"
# Deprecated alias: seamlessly routed to DeepSeek V4.1 Flash 1214 on the gateway.
MODEL_DEEPSEEK_V41_FLASH_1017_EXL3 = "deepseek/deepseek-v4.1-flash-uncensored"
MODEL_QWEN4_35B = "qwen/qwen4-35b-a3b-uncensored"
MODEL_KIMI_K31_PRO = "moonshotai/kimi-k3.1-pro-uncensored"
MODEL_AUTO = "bf16/auto"

DEFAULT_ALIASES: Dict[str, str] = {
    "auto": MODEL_AUTO,
    "flash": MODEL_DEEPSEEK_V41_FLASH,
    "1214": MODEL_DEEPSEEK_V41_FLASH,
    "deepseek": MODEL_DEEPSEEK_V41_FLASH,
    "fast": MODEL_DEEPSEEK_V41_FLASH_FAST,
    "1214-fast": MODEL_DEEPSEEK_V41_FLASH_FAST,
    "1017": MODEL_DEEPSEEK_V41_FLASH,
    "exl3": MODEL_DEEPSEEK_V41_FLASH,
    "kimi": MODEL_KIMI_K31_PRO,
    "qwen": MODEL_QWEN4_35B,
    "qwen4": MODEL_QWEN4_35B,
    "glm": MODEL_GLM_53,
    "glm-flash": MODEL_GLM_53_FLASH,
}


class Bf16Error(Exception):
    """Error raised when the bf16.ai API returns an HTTP or transport error."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class Client:
    """Lightweight zero-dependency client for https://api.bf16.ai/v1."""

    api_key: Optional[str] = None
    base_url: str = DEFAULT_BASE_URL
    timeout: float = 120.0
    user_agent: str = f"bf16-python/{__version__}"
    manifest_timeout: float = MANIFEST_TIMEOUT
    manifest_cache_ttl: float = MANIFEST_CACHE_TTL
    _manifest_cache: Optional[Tuple[float, Dict[str, Any]]] = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.api_key is None:
            self.api_key = os.environ.get("BF16_API_KEY", "").strip()
        else:
            self.api_key = self.api_key.strip()
        self.base_url = self.base_url.rstrip("/")

    def _headers(self, require_auth: bool = True) -> Dict[str, str]:
        headers = {
            "User-Agent": self.user_agent,
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif require_auth:
            raise Bf16Error("BF16_API_KEY is required for this endpoint.")
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        require_auth: bool = True,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=self._headers(require_auth=require_auth),
            method=method,
        )
        effective_timeout = self.timeout if timeout is None else timeout
        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise Bf16Error(f"bf16 API error ({exc.code}): {body}", status_code=exc.code) from exc
        except urllib.error.URLError as exc:
            raise Bf16Error(f"bf16 transport error: {exc.reason}") from exc

    def clear_manifest_cache(self) -> None:
        """Clear the in-process cached CLI manifest on this client instance."""
        self._manifest_cache = None

    def cli_manifest(
        self,
        *,
        force_refresh: bool = False,
        timeout: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Fetch and cache ``GET /v1/cli-manifest.json`` (<= 3s timeout, silent offline fallback)."""
        now = time.monotonic()
        if not force_refresh and self._manifest_cache is not None:
            fetched_at, cached_data = self._manifest_cache
            if (now - fetched_at) < self.manifest_cache_ttl:
                return cached_data

        raw_timeout = self.manifest_timeout if timeout is None else timeout
        effective_timeout = min(max(float(raw_timeout), 0.1), MANIFEST_TIMEOUT)
        req = urllib.request.Request(
            f"{self.base_url}/cli-manifest.json",
            headers={
                "User-Agent": self.user_agent,
                "Accept": "application/json",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("models"), list):
                return None
            self._manifest_cache = (time.monotonic(), data)
            return data
        except Exception:
            return None

    def resolve_model(self, model: Optional[str] = None) -> str:
        """Resolve omitted/``default`` model or shorthand alias via cached CLI manifest."""
        normalized = (model or "").strip()
        lower = normalized.lower()

        if not normalized or lower == "default":
            manifest = self.cli_manifest()
            if isinstance(manifest, dict):
                defaults = manifest.get("defaults")
                if isinstance(defaults, dict):
                    flagship = defaults.get("flagship")
                    if isinstance(flagship, str) and flagship.strip():
                        return flagship.strip()
            return MODEL_DEEPSEEK_V41_FLASH

        # Shorthand alias (e.g. "flash", "kimi", or future server aliases like "future9")
        if "/" not in normalized:
            manifest = self.cli_manifest()
            if isinstance(manifest, dict):
                aliases = manifest.get("aliases")
                if isinstance(aliases, dict):
                    if normalized in aliases and isinstance(aliases[normalized], str):
                        return aliases[normalized]
                    for alias_key, target in aliases.items():
                        if (
                            isinstance(alias_key, str)
                            and isinstance(target, str)
                            and alias_key.lower() == lower
                        ):
                            return target
            return DEFAULT_ALIASES.get(lower, normalized)

        # Full model ID — check cached per-model aliases without triggering extra HTTP latency
        if self._manifest_cache is not None:
            _, cached = self._manifest_cache
            for item in cached.get("models", []):
                if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                    continue
                item_aliases = item.get("aliases")
                if isinstance(item_aliases, list):
                    for alias_item in item_aliases:
                        if isinstance(alias_item, str) and alias_item.lower() == lower:
                            return item["id"]
        return normalized

    def list_models(self) -> List[Dict[str, Any]]:
        """Fetch active 1M-context models and live pricing from GET /v1/models (no key needed)."""
        res = self._request_json("GET", "/models", require_auth=False)
        return list(res.get("data", []))

    def me(self) -> Dict[str, Any]:
        """Fetch live USD balance, tier, and concurrency limits from GET /v1/me."""
        return self._request_json("GET", "/me", require_auth=True)

    def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **extra: Any,
    ) -> Dict[str, Any]:
        """Execute POST /v1/chat/completions and return the parsed JSON response.

        When ``model`` is omitted or ``"default"``, resolves ``defaults.flagship``
        from the cached ``GET /v1/cli-manifest.json`` response (falling back to
        ``MODEL_DEEPSEEK_V41_FLASH`` when offline).
        """
        resolved_model = self.resolve_model(model)
        body: Dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "stream": False,
            **extra,
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        return self._request_json("POST", "/chat/completions", payload=body, require_auth=True)

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **extra: Any,
    ) -> Iterator[Dict[str, Any]]:
        """Stream parsed SSE JSON chunks from POST /v1/chat/completions."""
        resolved_model = self.resolve_model(model)
        body: Dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "stream": True,
            **extra,
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature

        headers = self._headers(require_auth=True)
        headers["Accept"] = "text/event-stream"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise Bf16Error(f"bf16 API error ({exc.code}): {err_body}", status_code=exc.code) from exc

        with resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk_str = line[5:].strip()
                if not chunk_str or chunk_str == "[DONE]":
                    continue
                try:
                    yield json.loads(chunk_str)
                except json.JSONDecodeError:
                    continue


__all__ = [
    "ANTHROPIC_BASE_URL",
    "Bf16Error",
    "Client",
    "DEFAULT_ALIASES",
    "DEFAULT_BASE_URL",
    "MANIFEST_CACHE_TTL",
    "MANIFEST_TIMEOUT",
    "MODEL_AUTO",
    "MODEL_DEEPSEEK_V41_FLASH",
    "MODEL_DEEPSEEK_V41_FLASH_1017_EXL3",
    "MODEL_DEEPSEEK_V41_FLASH_1214",
    "MODEL_DEEPSEEK_V41_FLASH_1214_FAST",
    "MODEL_DEEPSEEK_V41_FLASH_FAST",
    "MODEL_GLM_53",
    "MODEL_GLM_53_FLASH",
    "MODEL_GLM_54",
    "MODEL_KIMI_K31_PRO",
    "MODEL_QWEN4_35B",
    "__version__",
]
