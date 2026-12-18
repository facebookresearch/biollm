# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Model clients and resumable batch execution."""

from __future__ import annotations

import fcntl
import hashlib
import inspect
import json
import os
import subprocess
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .files import read_json, read_jsonl
from .parsing import extract_json


@dataclass(frozen=True)
class Model:
    """One model endpoint.

    ``provider`` is ``openai``, ``anthropic``, ``gemini``, ``vllm`` (any OpenAI-compatible
    server at ``base_url``) or ``command`` (a program that reads the prompt on stdin and
    writes the answer to stdout). ``timeout`` is in seconds per call. A ``command`` model reports
    only its output and exit code, so it should exit non-zero when its output is incomplete;
    truncation cannot be detected otherwise.
    """

    name: str
    provider: str
    model: str = ""
    temperature: float = 0.0
    max_tokens: int = 6000
    base_url: str | None = None
    command: list[str] = field(default_factory=list)
    timeout: float = 1800.0


PROVIDERS = ("openai", "anthropic", "gemini", "vllm", "command")
ROLES = ("writers", "checker", "auditor", "judges", "chair", "extractor", "support_judge", "ranker", "teacher")
LIST_ROLES = ("writers", "judges")
KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}


def _check_model(path, name: str, spec) -> Model:
    """One model definition from the config, or stop with every problem found in it."""
    if not isinstance(spec, dict):
        raise SystemExit(f"{path}: model {name} must be an object")
    try:
        model = Model(name=name, **spec)
    except TypeError as error:
        raise SystemExit(f"{path}: model {name}: {error}") from None
    problems = []
    if model.provider not in PROVIDERS:
        problems.append(f"provider must be one of {', '.join(PROVIDERS)}")
    if model.provider == "command" and not (
        isinstance(model.command, list) and model.command and all(isinstance(c, str) for c in model.command)
    ):
        problems.append("command must be a non-empty list of strings")
    if model.provider == "vllm" and not model.base_url:
        problems.append("vllm models need base_url")
    if model.provider != "command" and not model.model:
        problems.append("model must name the endpoint's model")
    for key in ("temperature", "max_tokens", "timeout"):
        if not isinstance(getattr(model, key), (int, float)) or isinstance(getattr(model, key), bool):
            problems.append(f"{key} must be a number")
    if problems:
        raise SystemExit(f"{path}: model {name}: " + "; ".join(problems))
    return model


def load_config(path: Path | str) -> tuple[dict[str, Model], dict]:
    """Read and validate model definitions and role assignments from a JSON config."""
    config = read_json(path)
    if not isinstance(config, dict) or not isinstance(config.get("models"), dict):
        raise SystemExit(f"{path}: expected an object with a 'models' object")
    models = {name: _check_model(path, name, spec) for name, spec in config["models"].items()}
    roles = config.get("roles", {})
    if not isinstance(roles, dict):
        raise SystemExit(f"{path}: 'roles' must be an object")
    for role, value in roles.items():
        if role not in ROLES:
            raise SystemExit(f"{path}: unknown role {role} (roles: {', '.join(ROLES)})")
        names = value if isinstance(value, list) else [value]
        if (role in LIST_ROLES) != isinstance(value, list) or not names or not all(isinstance(n, str) for n in names):
            kind = "a non-empty list of model names" if role in LIST_ROLES else "one model name"
            raise SystemExit(f"{path}: role {role} must be {kind}")
        for name in names:
            if name not in models:
                raise SystemExit(f"{path}: role {role} uses undefined model {name}")
    return models, roles


def _missing_key(provider: str) -> str | None:
    """The environment variable a hosted provider needs when it is not set; None otherwise."""
    key = KEYS.get(provider)
    if key and not (os.environ.get(key) or (provider == "gemini" and os.environ.get("GOOGLE_API_KEY"))):
        return key
    return None


def check_credentials(*models: Model) -> None:
    """Stop before any work if an API model's key is not set."""
    for model in models:
        key = _missing_key(model.provider)
        if key:
            raise SystemExit(f"set {key} to use model {model.name}")


def fingerprint(*parts) -> str:
    """Short digest of JSON-serializable inputs, used to detect changed work items."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def model_spec(model: Model) -> dict:
    """The fields that determine a model's output (everything but the call timeout)."""
    return {k: v for k, v in asdict(model).items() if k != "timeout"}


def _clients():
    """A lookup of provider SDK clients, created once per thread, provider, base URL and timeout."""
    local = threading.local()

    def get(model: Model):
        key = (model.provider, model.base_url, model.timeout)
        cache = local.__dict__.setdefault("cache", {})
        if key not in cache:
            provider = model.provider
            if _missing_key(provider):
                raise ValueError(f"set {KEYS[provider]} to use {provider} models")
            if provider in ("openai", "vllm"):
                from openai import OpenAI

                api_key = os.environ["OPENAI_API_KEY"] if provider == "openai" else "EMPTY"
                # The SDKs do not retry; ``complete`` owns retries and backoff.
                cache[key] = OpenAI(base_url=model.base_url, api_key=api_key, timeout=model.timeout, max_retries=0)
            elif provider == "anthropic":
                from anthropic import Anthropic

                extra = {"base_url": model.base_url} if model.base_url else {}
                cache[key] = Anthropic(timeout=model.timeout, max_retries=0, **extra)
            elif provider == "gemini":
                from google import genai

                options = {"timeout": int(model.timeout * 1000), "retry_options": {"attempts": 1}}
                if model.base_url:
                    options["base_url"] = model.base_url
                cache[key] = genai.Client(http_options=options)
        return cache[key]

    return get


_client = _clients()
STOP = threading.Event()


class CallError(RuntimeError):
    """A model call failed after all retries."""


def _permanent(error: Exception) -> bool:
    """Configuration and request errors that a retry cannot fix."""
    if isinstance(error, (ValueError, KeyError, TypeError, ImportError, FileNotFoundError, PermissionError)):
        return True
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    return isinstance(status, int) and 400 <= status < 500 and status not in (408, 409, 429)


def complete(model: Model, prompt: str, retries: int = 4, cut_off_ok: bool = False, system: str | None = None) -> str:
    """The model's text reply to a single-turn prompt, with an optional system prompt.

    A ``command`` model receives the system prompt and the prompt on stdin, separated by a blank
    line. Transient failures, including empty replies and, unless ``cut_off_ok``, replies cut off
    at the token limit, are retried with exponential backoff; configuration and request errors
    are not.
    """
    for attempt in range(retries):
        if STOP.is_set():
            raise CallError("interrupted")
        try:
            return _complete(model, prompt, cut_off_ok, system)
        except Exception as error:
            if _permanent(error):
                raise
            if attempt == retries - 1 or STOP.is_set():
                raise CallError(f"{model.name}: {error}") from error
            STOP.wait(2**attempt * 5)
    raise AssertionError("unreachable")


ATTEMPTS = 3


def ask_json(
    model: Model,
    prompt: str,
    key: str,
    accept: Callable | None = None,
    attempts: int = ATTEMPTS,
    call: Callable[[Model, str], str] | None = None,
):
    """The JSON object holding ``key`` in the model's reply, or None when no attempt gives one.

    The model is asked again while the reply is malformed or ``accept`` rejects it. Call errors
    (transport, configuration) propagate so that the item is retried on the next run.
    """
    for _ in range(attempts):
        reply = (call or complete)(model, prompt)
        try:
            value = extract_json(reply, key)
        except ValueError:
            continue
        if accept is None or accept(value):
            return value
    return None


def _nonempty(text: str | None, stop: str | None = None, cut_off_ok: bool = False) -> str:
    """The reply text; an error for an empty reply or, unless ``cut_off_ok``, a cut-off one."""
    if stop in ("length", "max_tokens", "MAX_TOKENS") and not cut_off_ok:
        raise RuntimeError("reply cut off at the token limit")
    if not text or not text.strip():
        raise RuntimeError("empty reply")
    return text


def _complete(model: Model, prompt: str, cut_off_ok: bool = False, system: str | None = None) -> str:
    """One call to the model's provider, without retries."""
    if model.provider == "command":
        text = f"{system}\n\n{prompt}" if system else prompt
        result = subprocess.run(model.command, input=text, capture_output=True, text=True, timeout=model.timeout)
        if result.returncode:
            raise RuntimeError(f"exit {result.returncode}: {result.stderr.strip()[-500:]}")
        return _nonempty(result.stdout).strip()
    client = _client(model)
    messages = [{"role": "user", "content": prompt}]
    if model.provider in ("openai", "vllm"):
        messages = [{"role": "system", "content": system}, *messages] if system else messages
        limit = {"max_completion_tokens" if model.provider == "openai" else "max_tokens": model.max_tokens}
        reply = client.chat.completions.create(
            model=model.model, messages=messages, temperature=model.temperature, **limit
        )
        return _nonempty(reply.choices[0].message.content, reply.choices[0].finish_reason, cut_off_ok)
    if model.provider == "anthropic":
        extra = {"system": system} if system else {}
        # Recent SDK versions take no sampling parameters; temperature is sent only where accepted.
        if "temperature" in inspect.signature(client.messages.stream).parameters:
            extra["temperature"] = model.temperature
        with client.messages.stream(
            model=model.model, max_tokens=model.max_tokens, messages=messages, **extra
        ) as stream:
            message = stream.get_final_message()
        text = "".join(b.text for b in message.content if b.type == "text")
        return _nonempty(text, message.stop_reason, cut_off_ok)
    reply = client.models.generate_content(
        model=model.model,
        contents=prompt,
        config={
            "temperature": model.temperature,
            "max_output_tokens": model.max_tokens,
            **({"system_instruction": system} if system else {}),
        },
    )
    reason = reply.candidates[0].finish_reason if reply.candidates else None
    return _nonempty(reply.text, getattr(reason, "name", reason), cut_off_ok)


def _write_rows(path: Path, rows: Iterable[dict]) -> None:
    """Replace ``path`` with ``rows`` through a staging file, so a reader never sees a partial file."""
    staging = path.with_name(path.name + ".tmp")
    staging.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    staging.replace(path)


def run_jsonl(
    items: Iterable[dict],
    work: Callable[[dict], dict],
    out: Path | str,
    workers: int = 8,
    salt: object = None,
    keep: tuple[str, ...] = (),
) -> list[dict]:
    """Apply ``work`` to every item, append the results to ``out`` and return the rows for ``items``.

    Each row stores a fingerprint of its item and ``salt`` (such as the model definition). On a
    rerun, rows whose fingerprint still matches are kept and everything else is redone, so an
    interrupted run resumes and changed inputs or models are never silently reused; rows for items
    no longer in ``items`` are dropped. A failed item is recorded with its error and the item fields
    named in ``keep``, so later steps can score it, and is retried on the next run. Raises
    ``SystemExit`` with a non-zero code while any item is failing. Only one run may write ``out``
    at a time.
    """
    STOP.clear()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    items = list(items)
    ids = [item["id"] for item in items]
    if len(set(ids)) != len(ids):
        duplicate = next(i for i in ids if ids.count(i) > 1)
        raise SystemExit(f"duplicate item id {duplicate!r}")
    prints = {item["id"]: fingerprint(item, salt) for item in items}
    with open(out.with_name(out.name + ".lock"), "w") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another run is writing {out}") from None
        try:
            existing = read_jsonl(out) if out.exists() else []
            # Keep the latest finished row per current item whose fingerprint still matches.
            done = {r["id"]: r for r in existing if "error" not in r and prints.get(r["id"]) == r.get("fingerprint")}
            _write_rows(out, done.values())
            todo = [item for item in items if item["id"] not in done]
            write_lock = threading.Lock()

            def one(item: dict) -> None:
                try:
                    row = {"id": item["id"], **work(item), "fingerprint": prints[item["id"]]}
                except Exception as error:  # recorded and retried on the next run
                    row = {
                        "id": item["id"],
                        **{k: item[k] for k in keep if k in item},
                        "error": f"{type(error).__name__}: {error}",
                    }
                with write_lock, out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")

            pool = ThreadPoolExecutor(max(1, workers))
            try:
                list(pool.map(one, todo))
            except KeyboardInterrupt:
                STOP.set()
                print("interrupted; waiting for calls in flight to finish")
                pool.shutdown(wait=True, cancel_futures=True)
                raise SystemExit(f"interrupted; rerun the same command to resume {out}") from None
            pool.shutdown()
            # Rewrite the output in item order, so files and later steps do not depend on which
            # calls finished first.
            position = {item_id: i for i, item_id in enumerate(ids)}
            rows = sorted((r for r in read_jsonl(out) if r["id"] in prints), key=lambda r: position[r["id"]])
            _write_rows(out, rows)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
    failed = [r for r in rows if "error" in r]
    if failed:
        raise SystemExit(
            f"{len(failed)} of {len(items)} items failed (first: {failed[0]['error'][:300]}); "
            f"rerun the same command to retry them"
        )
    return rows
