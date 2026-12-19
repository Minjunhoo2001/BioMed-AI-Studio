# Release checklist — do not treat unchecked items as passed

- [ ] Release tests pass and local BM25 smoke succeeds.
- [ ] Browser pages (search, RAG, Agent, status) tested against actual backend.
- [ ] Real Agent direct + MCP handshake and tool result checks pass.
- [ ] Lesson 1.6 full benchmark reviewed, failures investigated.
- [ ] Human retrieval/claim/agent labels reviewed, limits reported (or explicitly pending in README).
- [ ] Reproduce setup in a fresh environment; document platform/version limitations.
- [ ] Review all source for secrets, private paths, licenses, personal information.
- [ ] Review public claims, exclude all real data and logs. Decide license yourself.
- [ ] Commit/tag release candidate; only mark stable v1.0 once acceptance criteria are met.
- [ ] No public exposure without authentication, rate limits, TLS and deployment review.

- [ ] RC2 real Agent benchmark and manual answer checks
- [ ] RAG quote verifier consistency and multilingual retrieval

- [ ] RC3 real quote audit and human entailment review
