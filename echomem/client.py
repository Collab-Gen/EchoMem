"""OpenAI-compatible LLM and Embedding client with stage-wise token accounting."""
from __future__ import annotations

import contextvars
import json
import os
import time
from pathlib import Path

import numpy as np
import tiktoken

THINKING_BY_STAGE = {
    "build": False,
    "retrieve": False,
    "answer": True,
    "judge_e2e": True,
    "judge_edr": False,
    "judge_bhr": False,
}

QUERY_INSTRUCTION = "Given a query, retrieve relevant memory records"

_stage = contextvars.ContextVar("echomem_stage", default="default")
_conv = contextvars.ContextVar("echomem_conv", default="global")
_arm = contextvars.ContextVar("echomem_arm", default="custom")
_cost_log_path: Path | None = None
_dotenv_loaded = False
_enc = tiktoken.get_encoding("cl100k_base")


def _load_dotenv_once() -> None:
    global _dotenv_loaded
    if _dotenv_loaded:
        return
    _dotenv_loaded = True
    for candidate in (Path.cwd() / ".env", Path(__file__).resolve().parents[1] / ".env"):
        if candidate.is_file():
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
            break


def get_embed_dim() -> int:
    _load_dotenv_once()
    return int(os.environ.get("ECHOMEM_EMBED_DIM", "4096"))


def configure_cost_log(path: Path | None) -> None:
    global _cost_log_path
    _cost_log_path = path


def set_context(*, arm: str | None = None, stage: str | None = None, conv_id: str | None = None) -> None:
    if arm is not None:
        _arm.set(arm)
    if stage is not None:
        _stage.set(stage)
    if conv_id is not None:
        _conv.set(conv_id)


def get_context() -> tuple[str, str, str]:
    """Return (arm, stage, conv_id) so worker threads can restore context."""
    return _arm.get(), _stage.get(), _conv.get()


def _thinking_enabled(override: bool | None = None) -> bool:
    if override is not None:
        return bool(override)
    return THINKING_BY_STAGE.get(_stage.get(), True)


def _should_send_thinking_param(model_name: str) -> bool:
    flag = os.environ.get("ECHOMEM_SEND_THINKING_PARAM", "auto").strip().lower()
    if flag in ("1", "true", "yes"):
        return True
    if flag in ("0", "false", "no"):
        return False
    return "deepseek" in model_name.lower() or "glm" in model_name.lower() or "qwen" in model_name.lower()


def _log(purpose: str, model: str, tokens_in: int, tokens_out: int, wall_s: float, mode: str | None = None) -> None:
    if _cost_log_path is None:
        return
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "arm": _arm.get(),
        "conv_id": _conv.get(),
        "stage": _stage.get(),
        "purpose": purpose,
        "model": model,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "wall_s": round(wall_s, 3),
    }
    if mode is not None:
        row["mode"] = mode
    _cost_log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(_cost_log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def llm_configuration() -> tuple[str, str, bool]:
    """Return the endpoint, model and thinking support, excluding credentials."""
    _load_dotenv_once()
    base_url = os.environ.get("ECHOMEM_LLM_BASE_URL", "https://api.deepseek.com/v1")
    model = os.environ.get("ECHOMEM_LLM_MODEL", "deepseek-flash")
    return base_url, model, _should_send_thinking_param(model)


def embedding_configuration() -> tuple[str, str, int]:
    """Return the embedding endpoint, model and dimension, excluding credentials."""
    _load_dotenv_once()
    return (
        os.environ.get("ECHOMEM_EMBED_BASE_URL", "http://localhost:8000/v1"),
        os.environ.get("ECHOMEM_EMBED_MODEL", "Qwen3-Embedding-8B"),
        get_embed_dim(),
    )


def llm(
    messages: list[dict],
    purpose: str = "",
    temperature: float = 1.0,
    thinking: bool | None = None,
    max_tokens: int | None = None,
) -> str:
    """Call the configured OpenAI-compatible chat completion endpoint."""
    from openai import OpenAI

    base_url, model, send_thinking = llm_configuration()
    api_key = os.environ.get("ECHOMEM_LLM_API_KEY", "")
    timeout_s = float(os.environ.get("ECHOMEM_LLM_TIMEOUT_S", "300"))
    max_retries = int(os.environ.get("ECHOMEM_LLM_MAX_RETRIES", "2"))

    if not api_key:
        raise RuntimeError("ECHOMEM_LLM_API_KEY is not set. Export it or set it in `.env` before running LLM stages.")

    think_on = _thinking_enabled(thinking)
    mode = "thinking_on" if think_on else "thinking_off"
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if send_thinking:
        kwargs["extra_body"] = {"thinking": {"type": "enabled" if think_on else "disabled"}}

    t0 = time.time()
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            cli = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout_s,
                max_retries=max_retries,
            )
            resp = cli.chat.completions.create(**kwargs)
            wall = time.time() - t0
            usage = resp.usage
            _log(
                purpose,
                model,
                getattr(usage, "prompt_tokens", 0) or 0,
                getattr(usage, "completion_tokens", 0) or 0,
                wall,
                mode=mode,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:  # noqa: BLE001
            status = getattr(e, "status_code", None)
            if isinstance(status, int) and 400 <= status < 500 and status not in (408, 429):
                raise
            last_err = e
            if attempt < 2:
                time.sleep(2 ** attempt)
    assert last_err is not None
    raise last_err


def embed(texts: list[str], is_query: bool = False, purpose: str = "") -> np.ndarray:
    """Encode texts into L2-normalized embedding vectors via OpenAI-compatible /embeddings."""
    from openai import OpenAI

    embed_url, embed_model, embed_dim = embedding_configuration()
    embed_key = os.environ.get("ECHOMEM_EMBED_API_KEY", "EMPTY") or "EMPTY"
    embed_batch = int(os.environ.get("ECHOMEM_EMBED_BATCH", "32"))

    if not texts:
        return np.zeros((0, embed_dim), dtype=np.float32)

    inputs = [
        f"Instruct: {QUERY_INSTRUCTION}\nQuery:{t}" if is_query else (t if t.strip() else " ")
        for t in texts
    ]
    t0 = time.time()
    vecs: list[list[float]] = []
    cli = OpenAI(api_key=embed_key, base_url=embed_url, timeout=120.0, max_retries=2)
    for i in range(0, len(inputs), embed_batch):
        batch = inputs[i : i + embed_batch]
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = cli.embeddings.create(model=embed_model, input=batch)
                ordered = sorted(resp.data, key=lambda d: d.index)
                vecs.extend(d.embedding for d in ordered)
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                if attempt < 2:
                    time.sleep(2 ** attempt)
        else:
            assert last_err is not None
            raise last_err

    arr = np.asarray(vecs, dtype=np.float32)
    if arr.shape[1] != embed_dim:
        raise RuntimeError(f"Embedding dimension mismatch: got {arr.shape[1]}, expected ECHOMEM_EMBED_DIM={embed_dim}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr = arr / norms
    tokens_in = sum(len(_enc.encode(t, disallowed_special=())) for t in inputs)
    _log(purpose, embed_model, tokens_in, 0, time.time() - t0)
    return arr
