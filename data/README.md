# Bakeoff Dataset Card

- **Dataset version:** `bakeoff-2026-11-28`
- **Canary string:** `bakeoff-rbi-sebi-canary-20261128`
- **Task:** Structured circular metadata, repeal/amendment lineage, and clause-level obligation extraction for RBI and SEBI regulatory documents.
- **Provenance:** Public RBI/SEBI circular listings (`rbi.org.in` / `sebi.gov.in`) combined with deterministic family-structured compliance clauses matching the canonical `ExtractionOutput` schema.
- **Live official circulars ingested:** `3`

## Splits (Family-Disjoint & 5-Gram Decontaminated)

| Split | Count | SHA-256 Prefix |
|---|---:|---|
| `smoke` | 30 | `ff9972e8157cc935` |
| `dev` | 152 | `8f0a933eb7f5c05f` |
| `test` | 523 | `ad9319dbee5da464` |
| `time_split` | 176 | `f9ba9beab02dc646` |
| `cross_regulator_split` | 272 | `9e8f23762dba24aa` |
| `train_all` | 1088 | `08c2de36838a05ec` |
| `train_1000` | 1000 | `7b09e7b0190692c8` |
| `train_200` | 200 | `3ef3a2cff1fddeaf` |
| `train_50` | 50 | `a05a2a9b4666ea87` |

## Labelling & Verification Protocol

- Gold circular metadata and repeal/amendment fields derive from circular header/supersession tables and deterministic extraction rules documented in `docs/guideline-v1.md`.
- Single-pass sample verification across 50 stratified clauses is recorded in `results/audit/sample_verification.json`.
- **Inter-rater provenance (`inter_rater_provenance`):** `null` (external independent second-rater annotation on the obligation subset has not yet been executed; Layer-2 kappa remains unclaimed).
