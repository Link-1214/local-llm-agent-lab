"""
Local LLM Lab - Local LLM Server and Client

역할:
- 설치 없는 llama.cpp `llama-server.exe`를 켜고 끈다(D-009).
- OpenAI 호환 `/v1/chat/completions`로 부르고, JSON 스키마를 걸면 그 형식대로만 답하게 한다(D-004).
- 응답마다 입력 처리·답 생성 토큰 수와 속도를 함께 돌려준다(D-005 측정표의 재료).

중요 정책:
- 서버는 127.0.0.1에만 열고 웹 채팅 화면은 끈다.
- 생각 모드(reasoning)는 끈다. 작은 모델이 생각에 토큰을 다 써 버리는 것을 막고, 시간을 예측 가능하게 한다.
- 표준 라이브러리(urllib, subprocess)만 쓴다(D-006).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_lab.errors import LLMError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = Path(os.environ.get("LLM_LAB_RUNTIME", PROJECT_ROOT / "runtime"))
DEFAULT_PORT = 8091
HEALTH_TIMEOUT_SECONDS = 180


@dataclass(frozen=True)
class LLMTimings:
    """Token counts and speeds reported by llama-server for one request."""

    prompt_tokens: int = 0
    prompt_per_second: float = 0.0
    predicted_tokens: int = 0
    predicted_per_second: float = 0.0
    cached_tokens: int = 0
    wall_seconds: float = 0.0


@dataclass(frozen=True)
class LLMReply:
    """Text of one reply, parsed JSON when a schema was used, and its timings."""

    text: str
    data: Any
    timings: LLMTimings
    finish_reason: str = ""


def find_server_binary() -> Path:
    """Return the newest llama-server.exe under runtime/llama, or raise LLMError."""
    candidates = sorted((RUNTIME_DIR / "llama").glob("*/llama-server.exe"))
    if not candidates:
        raise LLMError("runtime/llama 아래에 llama-server.exe가 없습니다. 패키지를 다시 풀어 주세요.")
    return candidates[-1]


def list_models() -> list[Path]:
    """Return GGUF model files under runtime/models (first shard only for split models)."""
    models = sorted((RUNTIME_DIR / "models").glob("*.gguf"))
    return [path for path in models if "-of-" not in path.name or "-00001-of-" in path.name]


def find_model(hint: str) -> Path:
    """Return the one model under runtime/models whose file name contains hint (e.g. "4B")."""
    matches = [path for path in list_models() if hint.lower() in path.name.lower()]
    if len(matches) != 1:
        names = ", ".join(path.name for path in list_models()) or "(없음)"
        raise LLMError(f"모델 '{hint}'를 하나로 고를 수 없습니다. 있는 모델: {names}")
    return matches[0]


class LlamaServer:
    """Start and stop one local llama-server process for a single model."""

    def __init__(
        self,
        model_path: Path,
        *,
        port: int = DEFAULT_PORT,
        threads: int | None = None,
        context_size: int = 8192,
        log_path: Path | None = None,
    ) -> None:
        self.model_path = model_path
        self.port = port
        self.threads = threads
        self.context_size = context_size
        self.log_path = log_path
        self.load_seconds = 0.0
        self._process: subprocess.Popen[bytes] | None = None
        self._log_handle: Any = None

    @property
    def base_url(self) -> str:
        """Return the HTTP base URL of the running server."""
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        """Launch the server and block until /health answers or raise LLMError."""
        if not self.model_path.exists():
            raise LLMError(f"모델 파일이 없습니다: {self.model_path.name}")
        if _health_ok(self.base_url):
            raise LLMError(f"{self.port}번 포트를 이미 다른 프로그램이 쓰고 있습니다.")
        command = [
            str(find_server_binary()),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.context_size),
            "-np", "1",
            "--reasoning", "off",
            "--no-webui",
        ]
        if self.threads:
            command += ["-t", str(self.threads)]
        self._log_handle = self.log_path.open("wb") if self.log_path else subprocess.DEVNULL
        started = time.perf_counter()
        self._process = subprocess.Popen(
            command,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        while time.perf_counter() - started < HEALTH_TIMEOUT_SECONDS:
            if self._process.poll() is not None:
                self.stop()
                raise LLMError("로컬 LLM 서버가 켜지다가 꺼졌습니다. 로그를 확인해 주세요.", detail=str(self.log_path))
            if _health_ok(self.base_url):
                self.load_seconds = time.perf_counter() - started
                return
            time.sleep(0.25)
        self.stop()
        raise LLMError(f"로컬 LLM 서버가 {HEALTH_TIMEOUT_SECONDS}초 안에 준비되지 않았습니다.")

    def stop(self) -> None:
        """Terminate the server process if it is running."""
        try:
            if self._process and self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self._process.kill()
        finally:
            if self._log_handle not in (None, subprocess.DEVNULL):
                self._log_handle.close()
            self._process = None
            self._log_handle = None

    def __enter__(self) -> LlamaServer:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()


class LocalLLM:
    """Minimal client for llama-server's OpenAI-compatible chat endpoint."""

    def __init__(self, base_url: str, *, timeout_seconds: float = 900) -> None:
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        seed: int = 7,
    ) -> LLMReply:
        """Send one chat request; with a schema the reply is parsed JSON or LLMError is raised."""
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "cache_prompt": True,
        }
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": schema, "strict": True},
            }
        started = time.perf_counter()
        response = _post_json(f"{self.base_url}/v1/chat/completions", payload, timeout_seconds=self.timeout_seconds)
        wall_seconds = time.perf_counter() - started

        try:
            choice = response["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as error:
            raise LLMError("로컬 LLM 응답 형식이 예상과 다릅니다.", detail=json.dumps(response)[:500]) from error
        timings = _read_timings(response, wall_seconds)
        data = None
        if schema is not None:
            try:
                data = json.loads(text)
            except json.JSONDecodeError as error:
                reason = "답이 길이 한도에서 잘렸습니다" if choice.get("finish_reason") == "length" else "JSON이 깨졌습니다"
                raise LLMError(f"로컬 LLM의 답을 JSON으로 읽을 수 없습니다({reason}).", detail=text[:500]) from error
        return LLMReply(text=text, data=data, timings=timings, finish_reason=str(choice.get("finish_reason", "")))


def _read_timings(response: dict[str, Any], wall_seconds: float) -> LLMTimings:
    raw = response.get("timings") or {}
    usage = response.get("usage") or {}
    return LLMTimings(
        prompt_tokens=int(raw.get("prompt_n", usage.get("prompt_tokens", 0))),
        prompt_per_second=float(raw.get("prompt_per_second", 0.0)),
        predicted_tokens=int(raw.get("predicted_n", usage.get("completion_tokens", 0))),
        predicted_per_second=float(raw.get("predicted_per_second", 0.0)),
        cached_tokens=int(raw.get("cache_n", 0)),
        wall_seconds=round(wall_seconds, 2),
    )


def _post_json(url: str, payload: dict[str, Any], *, timeout_seconds: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")[:500]
        raise LLMError(f"로컬 LLM 서버가 오류를 돌려줬습니다(HTTP {error.code}).", detail=body) from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise LLMError("로컬 LLM 서버에 연결할 수 없거나 시간이 초과됐습니다.", detail=str(error)) from error


def _health_ok(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=2) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False
