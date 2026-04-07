# ADR-0004: Whole-Circular Long Context vs C3 Hybrid Retrieval

- **Status:** Accepted (`2026-11-28`)
- **Decision:** `drop_retrieval_prefer_whole_circular`
- **Measured Evidence:** Whole-circular context outperformed or tied retrieval with lower latency (5.00% vs 0.00%, p50 3745.7ms vs 15669.6ms).
- **Needs-Context Slice (`n=24`):** Whole circular `0.00%` vs Hybrid `c3_local` (`BM25 + Qwen/Qwen3-Embedding-0.6B`, RRF `k=60`) `0.00%`.
