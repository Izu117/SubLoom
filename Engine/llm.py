"""Local llama-server lifecycle and live translation clients."""

from __future__ import annotations

from contextlib import contextmanager
from http.client import HTTPException
from ipaddress import ip_address
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from Engine.config import LLAMA_SERVER


class IncompleteResponse(RuntimeError):
    """Raised when the LLM hits max_tokens or emits invalid JSON before completing."""


def compact_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class GoogleFreeTranslator:
    """Translate a short transcript using Google's public web endpoints."""

    def translate(self, text: str, *, src_lang: str, tgt_lang: str) -> str:
        languages = {
            "sl": "zh-CN" if src_lang == "zh" else src_lang,
            "tl": "zh-CN" if tgt_lang == "zh" else tgt_lang,
        }
        primary = urlencode({"client": "gtx", **languages, "dt": "t", "q": text})
        try:
            with urlopen(f"https://translate.googleapis.com/translate_a/single?{primary}", timeout=6) as response:
                data = json.load(response)
        except HTTPError as exc:
            exc.close()
            if exc.code != 429 and not 500 <= exc.code < 600:
                raise RuntimeError(f"Google Translate failed (HTTP {exc.code}).") from None
        except (URLError, TimeoutError, HTTPException):
            pass
        except (OSError, ValueError):
            raise RuntimeError("Google Translate returned an unreadable response.") from None
        else:
            if isinstance(data, list) and data and isinstance(data[0], list):
                return self._join([row[0] for row in data[0] if isinstance(row, list) and row])
            raise RuntimeError("Google Translate returned an invalid response.")

        time.sleep(0.35)
        fallback = urlencode({"client": "dict-chrome-ex", **languages, "q": text})
        try:
            with urlopen(f"https://clients5.google.com/translate_a/t?{fallback}", timeout=6) as response:
                data = json.load(response)
        except HTTPError as exc:
            exc.close()
            raise RuntimeError(f"Google Translate unavailable (HTTP {exc.code}).") from None
        except (OSError, ValueError, HTTPException):
            raise RuntimeError("Google Translate unavailable.") from None

        if isinstance(data, list) and data:
            # This endpoint returns one result per q, with an optional detected language.
            return self._join(data[0][:1] if isinstance(data[0], list) else data[:1])
        if isinstance(data, dict) and isinstance(data.get("sentences"), list):
            return self._join([row.get("trans") for row in data["sentences"] if isinstance(row, dict)])
        raise RuntimeError("Google Translate returned an invalid response.")

    @staticmethod
    def _join(segments: list[Any]) -> str:
        parts = [part.strip() for part in segments if isinstance(part, str) and part.strip()]
        if not parts:
            raise RuntimeError("Google Translate returned no translation.")
        return " ".join(parts)


class OpenAICompatibleChat:
    """OpenAI-style chat completions for local servers and remote providers."""

    def __init__(self, base_url: str, *, api_key: str | None = None, model: str | None = None) -> None:
        url = urlsplit(base_url)
        if (not base_url.startswith(("http://", "https://")) or not url.hostname
                or url.username is not None or url.query or url.fragment):
            raise ValueError("LLM URL must be an http:// or https:// base URL without credentials, query, or fragment.")
        base = base_url.rstrip("/")
        self.endpoint = base + ("/chat/completions" if url.path.rstrip("/").endswith("/v1") else "/v1/chat/completions")
        self.api_key = api_key
        self.model = model or "default"
        try:
            loopback = ip_address(url.hostname).is_loopback
        except ValueError:
            loopback = url.hostname.rstrip(".") == "localhost"
        self.online = not loopback
        self.opener = build_opener() if self.online else build_opener(ProxyHandler({}))

    def _request(self, payload: dict[str, Any]) -> Any:
        request = Request(self.endpoint, data=compact_json(payload).encode("utf-8"),
                          headers={"Content-Type": "application/json"})
        if self.api_key:
            request.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        with self.opener.open(request, timeout=30) as response:
            return json.load(response)

    def ask_json(
        self,
        system_prompt: str,
        user_payload: Any,
        schema: dict[str, Any],
        *,
        tokens: int = 2048,
        temperature: float = 0.15,
    ) -> dict[str, Any]:
        user_text = user_payload if isinstance(user_payload, str) else compact_json(user_payload)
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "result", "strict": True, "schema": schema},
            },
            "temperature": temperature,
            "max_tokens": tokens,
        }
        try:
            try:
                response = self._request(payload)
            except HTTPError as exc:
                exc.close()
                if exc.code not in (400, 422):
                    raise
                payload.pop("response_format")
                response = self._request(payload)
        except HTTPError as exc:
            exc.close()
            raise RuntimeError(f"OpenAI-compatible API failed (HTTP {exc.code}).") from None
        except (OSError, HTTPException):
            raise RuntimeError("OpenAI-compatible API unavailable.") from None
        except ValueError:
            raise IncompleteResponse("OpenAI-compatible API returned invalid JSON.") from None

        try:
            choice = response["choices"][0]
            if choice.get("finish_reason") == "length":
                raise IncompleteResponse("OpenAI-compatible API reached max_tokens before finishing JSON.")
            content = choice["message"]["content"].strip()
            if content.startswith("```") and content.endswith("```"):
                content = content[3:-3].strip()
                if content[:4].lower() == "json":
                    content = content[4:].lstrip()
            try:
                result = json.loads(content)
            except json.JSONDecodeError:
                idx = content.find("{")
                if idx < 0:
                    raise
                result, _ = json.JSONDecoder().raw_decode(content, idx)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise IncompleteResponse("OpenAI-compatible API returned invalid JSON content.") from None
        if not isinstance(result, dict):
            raise IncompleteResponse("Expected a JSON object from the OpenAI-compatible API.")
        return result


class LocalChat:
    """Minimal loopback HTTP client for llama-server OpenAI-compatible API."""

    def __init__(self, port: int, api_key: str) -> None:
        self.base = f"http://127.0.0.1:{port}"
        self.api_key = api_key
        self.opener = build_opener(ProxyHandler({}))

    def request(self, path: str, payload: Any = None, timeout: int = 300) -> dict[str, Any]:
        body = None if payload is None else compact_json(payload).encode("utf-8")
        req = Request(
            self.base + path,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with self.opener.open(req, timeout=timeout) as resp:
            return json.load(resp)

    def ask_json(
        self,
        system_prompt: str,
        user_payload: Any,
        schema: dict[str, Any],
        *,
        tokens: int = 2048,
        temperature: float = 0.15,
    ) -> dict[str, Any]:
        user_text = user_payload if isinstance(user_payload, str) else compact_json(user_payload)
        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "result", "strict": True, "schema": schema},
            },
            "temperature": temperature,
            "seed": 42,
            "max_tokens": tokens,
        }
        try:
            choice = self.request("/v1/chat/completions", payload)["choices"][0]
        except HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"llama-server HTTP {err.code}: {detail}") from err

        if choice.get("finish_reason") == "length":
            raise IncompleteResponse("llama-server reached max_tokens before finishing JSON")

        raw_content = choice["message"]["content"]
        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise IncompleteResponse(f"Invalid JSON from llama-server: {exc}") from exc

        if not isinstance(parsed, dict):
            raise IncompleteResponse("Expected JSON object from llama-server")
        return parsed


@contextmanager
def llama_server(
    log_dir: Path,
    *,
    model_path: Path,
    gpu_layers: int = 99,
    ctx_size: int = 4096,
    flash_attn: bool = True,
    server_path: Path | None = None,
    log_name: str = "llama.log",
) -> Iterator[LocalChat]:
    """Start llama-server on a loopback ephemeral port and guarantee termination on exit."""
    exe = (server_path or LLAMA_SERVER).resolve(strict=True)
    model = model_path.resolve(strict=True)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    api_key = secrets.token_hex(24)
    command = [
        str(exe),
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--n-gpu-layers",
        str(gpu_layers),
        "--ctx-size",
        str(ctx_size),
        "--parallel",
        "1",
        "--no-webui",
        "--api-key",
        api_key,
    ]
    if flash_attn:
        command.extend(["--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_name
    client = LocalChat(port, api_key)
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}

    with log_path.open("wb") as stream:
        proc = subprocess.Popen(
            command,
            cwd=exe.parent,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env=clean_env,
        )
        try:
            deadline = time.monotonic() + 240.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited with code {proc.returncode}. See {log_path}")
                try:
                    if client.request("/health", timeout=2).get("status") == "ok":
                        break
                except (URLError, TimeoutError, OSError):
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError(f"llama-server startup timed out. See {log_path}")
            yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
