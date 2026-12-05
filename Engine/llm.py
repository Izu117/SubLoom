"""Local llama-server lifecycle (CUDA/Vulkan, GTX/RTX flash-attn aware) and strict JSON client."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from Engine.config import LLAMA_SERVER


class IncompleteResponse(RuntimeError):
    """Raised when the LLM hits max_tokens or emits invalid JSON before completing."""


def compact_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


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
