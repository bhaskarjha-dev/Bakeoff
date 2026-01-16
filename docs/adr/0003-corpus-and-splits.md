# ADR-0003: Corpus Ingestion, Family Isolation, and Decontamination

- **Status:** Accepted (`2026-11-28`)
- **Context:** Regulatory circulars frequently amend or supersede prior circulars under linked identifier graphs, risking split leakage and temporal look-ahead bias if sampled naively by clause.
- **Decision:**
  - Group documents into connected components over `amended_or_replaced` / `supersedes` edges so entire circular families reside in exactly one split (`smoke`, `dev`, `test`, `time_split`, `cross_regulator_split`, `train`).
  - Hold out recent circulars (`issue_date >= 2025-10-01`) into `time_split` and unseen SEBI department/entity families into `cross_regulator_split`.
  - Drop any holdout clause whose 5-gram token Jaccard similarity against `train` or `dev` reaches `>= 0.80` before freezing `data/manifest.json`.
  - Provide deterministic offline corpus generation alongside live RBI/SEBI circular metadata fetching and the `CITERIGHT_CORPUS_URI` seam.
- **Revisit Trigger:** Re-generate splits (`make data`) and increment dataset version whenever an external C1 corpus snapshot is attached.
