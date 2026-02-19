"""Direct C5 multi-provider SDK client (google-genai, openai, anthropic, vLLM) with SQLite cache."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from bakeoff.schema import export_extraction_json_schema
from bakeoff.telemetry import record_llm_span


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM generation response with token accounting and list-price cost."""

    text: str
    resolved_model: str
    provider: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    cost_inr: float
    cache_hit: bool = False


class TokenBucketPacer:
    """Thread-safe RPM/TPM token-bucket rate limiter."""

    def __init__(self, rpm: int = 30) -> None:
        self.min_interval = 60.0 / max(1, rpm)
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait_if_needed(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_call = time.monotonic()


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load a YAML configuration file into a typed dictionary."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def compute_cost_from_prices(
    model_id: str,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    prices: dict[str, Any],
) -> tuple[float, float]:
    """Compute list-price USD and INR cost from configs/prices.yaml."""
    rates_map = prices.get("token_rates_usd_per_1m", {})
    rates = (
        rates_map.get(model_id)
        or rates_map.get("self_hosted_12gb_ada")
        or {
            "input": 0.15,
            "cached_input": 0.05,
            "output": 0.60,
        }
    )
    uncached_in = max(0, input_tokens - cached_input_tokens)
    usd = (
        uncached_in * float(rates["input"])
        + cached_input_tokens * float(rates.get("cached_input", rates["input"]))
        + output_tokens * float(rates["output"])
    ) / 1_000_000.0
    fx = float(prices.get("exchange_rate", {}).get("usd_to_inr", 84.5))
    return round(usd, 8), round(usd * fx, 6)


class DirectLLMClient:
    """Official-SDK-only router with exact-match SQLite cache and C5/C6 metering."""

    def __init__(
        self,
        models_path: Path,
        prices_path: Path,
        cache_db: Path,
        rpm: int = 30,
    ) -> None:
        self.models_cfg = load_yaml_config(models_path)
        self.prices_cfg = load_yaml_config(prices_path)
        self.cache_db = cache_db
        self.cache_db.parent.mkdir(parents=True, exist_ok=True)
        self._pacer = TokenBucketPacer(rpm=rpm)
        self._init_cache()

    def _init_cache(self) -> None:
        with sqlite3.connect(self.cache_db) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    cached_input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def resolve_alias(self, alias: str) -> tuple[str, str]:
        """Resolve alias to (provider, model_id) honoring configured fallbacks when keys are absent."""
        aliases = self.models_cfg.get("aliases", {})
        if alias not in aliases:
            return "vllm", alias
        entry = aliases[alias]
        primary_key = entry.get("env_key", "")
        if not primary_key or os.environ.get(primary_key, "").strip():
            return str(entry["provider"]), str(entry["model_id"])
        for fb in entry.get("fallbacks", []):
            fb_key = fb.get("env_key", "")
            if not fb_key or os.environ.get(fb_key, "").strip():
                return str(fb["provider"]), str(fb["model_id"])
        return str(entry["provider"]), str(entry["model_id"])

    @staticmethod
    def _cache_key(
        model_id: str,
        messages: list[dict[str, str]],
        schema_json: str,
        temperature: float,
    ) -> str:
        msg_sha = hashlib.sha256(json.dumps(messages, sort_keys=True).encode("utf-8")).hexdigest()
        sch_sha = hashlib.sha256(schema_json.encode("utf-8")).hexdigest()
        raw = f"{model_id}|{msg_sha}|{sch_sha}|{temperature:.3f}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _lookup_cache(self, key: str) -> tuple[str, str, str, int, int, int] | None:
        with sqlite3.connect(self.cache_db) as conn:
            row = conn.execute(
                """
                SELECT provider, model_id, response_text, input_tokens, cached_input_tokens, output_tokens
                FROM llm_cache WHERE cache_key = ?
                """,
                (key,),
            ).fetchone()
        if row is None:
            return None
        return (str(row[0]), str(row[1]), str(row[2]), int(row[3]), int(row[4]), int(row[5]))

    def _store_cache(
        self,
        key: str,
        provider: str,
        model_id: str,
        response_text: str,
        input_tokens: int,
        cached_input_tokens: int,
        output_tokens: int,
    ) -> None:
        with sqlite3.connect(self.cache_db) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache
                (cache_key, provider, model_id, response_text, input_tokens, cached_input_tokens, output_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    provider,
                    model_id,
                    response_text,
                    input_tokens,
                    cached_input_tokens,
                    output_tokens,
                    time.time(),
                ),
            )
            conn.commit()

    def _call_google(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        temperature: float,
    ) -> tuple[str, int, int, int]:
        from google import genai
        from google.genai import types

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY is not configured.")
        client = genai.Client(api_key=api_key)
        prompt_text = "\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in messages)

        # Prefer modern Interactions API when available; fall back to generate_content.
        if hasattr(client, "interactions"):
            try:
                interaction = client.interactions.create(
                    model=model_id,
                    input=prompt_text,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                )
                text = getattr(interaction, "output_text", None) or ""
                usage = getattr(interaction, "usage", None)
                in_tok = int(getattr(usage, "input_tokens", 0) or 0)
                cached_tok = int(getattr(usage, "cached_input_tokens", 0) or 0)
                out_tok = int(getattr(usage, "output_tokens", 0) or 0)
                if text:
                    return text, in_tok, cached_tok, out_tok
            except Exception:
                pass

        cfg = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )
        resp = client.models.generate_content(model=model_id, contents=prompt_text, config=cfg)
        text = resp.text or ""
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        cached_tok = int(getattr(usage, "cached_content_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        return text, in_tok, cached_tok, out_tok

    def _call_openai_compatible(
        self,
        provider: str,
        model_id: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        temperature: float,
    ) -> tuple[str, int, int, int]:
        from openai import OpenAI

        base_url: str | None = None
        api_key = ""
        if provider == "groq":
            base_url = "https://api.groq.com/openai/v1"
            api_key = os.environ.get("GROQ_API_KEY", "")
        elif provider == "mistral":
            base_url = "https://api.mistral.ai/v1"
            api_key = os.environ.get("MISTRAL_API_KEY", "")
        elif provider == "vllm":
            base_url = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
            api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
        else:
            api_key = os.environ.get("OPENAI_API_KEY", "")

        if not api_key:
            raise RuntimeError(f"API key missing for provider '{provider}'.")

        client = OpenAI(api_key=api_key, base_url=base_url)
        resp = client.chat.completions.create(
            model=model_id,
            messages=cast(Any, messages),
            temperature=temperature,
            response_format=cast(
                Any,
                {
                    "type": "json_schema",
                    "json_schema": {"name": "ExtractionOutput", "schema": schema, "strict": False},
                },
            ),
        )
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        details = getattr(usage, "prompt_tokens_details", None)
        cached_tok = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        return text, in_tok, cached_tok, out_tok

    def _call_anthropic(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        temperature: float,
    ) -> tuple[str, int, int, int]:
        from anthropic import Anthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not configured.")
        client = Anthropic(api_key=api_key)
        sys_msgs = [m["content"] for m in messages if m["role"] == "system"]
        user_msgs = [
            {"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"
        ]
        resp = client.messages.create(
            model=model_id,
            max_tokens=1536,
            system="\n".join(sys_msgs) if sys_msgs else "",
            messages=cast(Any, user_msgs),
            tools=cast(
                Any,
                [
                    {
                        "name": "emit_extraction",
                        "description": "Return structured circular extraction JSON.",
                        "input_schema": schema,
                    }
                ],
            ),
            tool_choice=cast(Any, {"type": "tool", "name": "emit_extraction"}),
            extra_body={"temperature": temperature} if temperature > 0.0 else None,
        )
        text = "{}"
        for block in resp.content:
            if getattr(block, "type", "") == "tool_use":
                text = json.dumps(getattr(block, "input", {}))
                break
        usage = resp.usage
        in_tok = getattr(usage, "input_tokens", 0) or 0
        cached_tok = getattr(usage, "cache_read_input_tokens", 0) or 0
        out_tok = getattr(usage, "output_tokens", 0) or 0
        return text, in_tok, cached_tok, out_tok

    def generate_structured(
        self,
        *,
        alias: str,
        messages: list[dict[str, str]],
        case_id: str = "adhoc",
        run_id: str = "local",
        temperature: float = 0.0,
        schema: dict[str, Any] | None = None,
        mock_response_fn: Any = None,
    ) -> LLMResponse:
        """Generate schema-constrained JSON via direct SDK with exact-match caching and metering."""
        active_schema = schema or export_extraction_json_schema()
        schema_json = json.dumps(active_schema, sort_keys=True)
        provider, model_id = self.resolve_alias(alias)
        key = self._cache_key(model_id, messages, schema_json, temperature)

        cached = self._lookup_cache(key)
        if cached is not None:
            c_prov, c_model, text, in_tok, cached_tok, out_tok = cached
            usd, inr = compute_cost_from_prices(
                c_model, in_tok, cached_tok, out_tok, self.prices_cfg
            )
            record_llm_span(
                provider=c_prov,
                operation="generate_structured",
                request_model=c_model,
                response_model=c_model,
                input_tokens=in_tok,
                cached_input_tokens=cached_tok,
                output_tokens=out_tok,
                cost_usd=usd,
                cost_inr=inr,
                case_id=case_id,
                run_id=run_id,
            )
            return LLMResponse(
                text=text,
                resolved_model=c_model,
                provider=c_prov,
                input_tokens=in_tok,
                cached_input_tokens=cached_tok,
                output_tokens=out_tok,
                latency_ms=1.0,
                cost_usd=usd,
                cost_inr=inr,
                cache_hit=True,
            )

        t0 = time.perf_counter()
        if mock_response_fn is not None:
            text, in_tok, cached_tok, out_tok = mock_response_fn(model_id, messages, active_schema)
        else:
            self._pacer.wait_if_needed()
            if provider == "google":
                text, in_tok, cached_tok, out_tok = self._call_google(
                    model_id, messages, active_schema, temperature
                )
            elif provider in ("openai", "groq", "mistral", "vllm"):
                text, in_tok, cached_tok, out_tok = self._call_openai_compatible(
                    provider, model_id, messages, active_schema, temperature
                )
            elif provider == "anthropic":
                text, in_tok, cached_tok, out_tok = self._call_anthropic(
                    model_id, messages, active_schema, temperature
                )
            else:
                raise ValueError(
                    f"Unsupported direct SDK provider '{provider}' for alias '{alias}'."
                )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        self._store_cache(key, provider, model_id, text, in_tok, cached_tok, out_tok)
        usd, inr = compute_cost_from_prices(model_id, in_tok, cached_tok, out_tok, self.prices_cfg)
        record_llm_span(
            provider=provider,
            operation="generate_structured",
            request_model=model_id,
            response_model=model_id,
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            output_tokens=out_tok,
            cost_usd=usd,
            cost_inr=inr,
            case_id=case_id,
            run_id=run_id,
        )
        return LLMResponse(
            text=text,
            resolved_model=model_id,
            provider=provider,
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            output_tokens=out_tok,
            latency_ms=round(latency_ms, 3),
            cost_usd=usd,
            cost_inr=inr,
            cache_hit=False,
        )
