# Third-party code acknowledgements

The local web workspace adapts code from [DaoshanGui/PaperAgent](https://github.com/DaoshanGui/PaperAgent), with the author's authorization confirmed by this project's maintainer. Original authors retain their rights.

| Upstream file | Use in this repository | Upstream blob |
|---|---|---|
| `web/static/style.css` | Workspace layout and responsive styles | `b8a8b3b3cabeb10cbe81735447dba3b740d98e79` |
| `web/static/app.js` | Browser navigation, SSE reconnection and source reader | `ddad3f8a5b1c8e3b37f2ceefad4706cc18d5823e` |
| `web/pdf_reader.py` | PDF character overlay, adapted offset construction | `db17e54b88acd9370928a2910f0a64f03de97435` |
| `web/streaming.py` | Thread-safe live snapshots and server-sent events | `ff10be7ef76299ef8e815ddd6b73eedf306110e3` |
| `web/store.py` | SQLite job access and projection pattern | `e21fcc6bc867b2eb4c86494dc59d4b5adeb6d039` |
| `web/presentation.py` | Safe Markdown token rendering | `50e17fc348f72d4ea266c7b2bd91eb260a1cb532` |
| `retrieval/query.py` | Explicit English lexical-query validation | `28d77cd26e2c59a8b7040dd7637f9cc21ad56510` |

The document lifecycle, SQLAlchemy catalog, persisted FAISS indexes, hybrid retrievers, model adapters, Agent Loop and conversation service are the existing Research RAG Agent implementation. The workspace adapter uses these services and their source/version validation. The upstream agent, corpus, model state and conversation database are not imported.

The research-memory and role-view contracts additionally adapt patterns from
`pipeline/memory.py` and `pipeline/prompt_context.py` at PaperAgent commit
`6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b`. The bounded evidence-gap refinement
follows the `EvidenceRefiner` pattern in `pipeline/stages.py`. Content-addressed
experiment validation follows `eval/checkpoints.py`. These mechanisms are
implemented against this repository's SQL conversations, immutable indexes,
provider protocol and citation registry in `src/agent/research_memory.py`,
`src/agent/multi_research.py`, `src/storage/run_checkpoints.py`, and
`src/evaluation/multi_agent.py`. The upstream evaluation checkpoint helper is
not presented as a production execution-resume engine.

The 2026-11-24 quality upgrade further adapts mechanisms from the same pinned
PaperAgent version:

| Upstream mechanism | Local implementation |
|---|---|
| `pipeline/stages.py`: partial-answer decisions and per-unit citation audits | `src/agent/answer_audit.py`, `src/agent/multi_research.py`; adds separate question-coverage checks |
| `retrieval/rerank.py`: contextual passages and rank blending | `src/retrieval/cross_encoder.py`; scoped immutable sources, lazy local model cache and explicit fallback |
| `eval/audit_refusals.py`: actual-text behavior classification | `src/evaluation/refusal_audit.py`, `scripts/audit_refusals.py` |
| `eval/run_token_efficiency.py`, `eval/run_long_memory.py`: frozen evidence, isolated dialogue arms and confirmed-call reuse | `src/evaluation/quality_upgrade.py`, `scripts/run_quality_upgrade_benchmark.py` and its cost/memory entry points |

The local long-memory comparison uses off/rules/wide provenance projections.
It does not include the upstream model-based semantic compressor. Experiment
scores, training data, conversations and API credentials are not imported.

The reference-protocol evaluation additionally uses the pinned project's
`eval/data/M.jsonl`, `I.jsonl`, `R.jsonl`, `B.jsonl`, `E.jsonl` and
`long_memory.jsonl`, and its published paper metadata. Dataset provenance and
raw-file hashes are recorded in `benchmarks/reference_protocol/upstream_manifest.json`.
Pinned extraction/chunking utilities are retained with their original source in
the local reference-data directory. Public publisher PDFs are independently
downloaded and verified; upstream evaluation scores and private conversations
are not imported. The local adaptation and its limits are described in
`docs/reference_protocol_evaluation.md`.
