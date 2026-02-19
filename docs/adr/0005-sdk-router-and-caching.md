# ADR-0005: Direct Official SDK Gateway and Exact-Match SQLite Cache

- **Status:** Accepted (`2026-11-28`)
- **Context:** Hosted and local LLM arms require reproducible token accounting, provider-native JSON Schema constraints, rate-limit pacing, and zero-cost reruns without third-party proxy layers.
- **Decision:**
  - Implement `src/bakeoff/llm.py` directly over `google-genai`, `openai` (covering OpenAI, Groq, Mistral, and local vLLM OpenAI-compatible HTTP servers), and `anthropic`.
  - Cache responses in `cache/llm_cache.sqlite` keyed deterministically by `(model_id, messages_sha256, schema_sha256, temperature)`.
  - Meter every response using dated list prices from `configs/prices.yaml` and emit OpenTelemetry GenAI semantic attributes via `src/bakeoff/telemetry.py`.
- **Revisit Trigger:** Adapt provider adapter methods if upstream SDK structured-output parameters change.
