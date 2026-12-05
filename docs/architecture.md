# Architecture and data contracts

The browser communicates with a FastAPI service. Uploads are syntax-validated and
persisted under a server-generated UUID. A persistent single-worker queue starts
a separate Python process for geometry/neural/numerical execution. Status changes
are atomic. Cancelled or interrupted jobs retain their partial evidence.

## Public contract

- `POST /api/runs`: multipart `ap242`, `qif`, `material`, `notes`, `execution_mode`.
- `GET /api/runs`: persistent new-run history.
- `GET /api/runs/{id}`: state, progress and current stage.
- `POST /api/runs/{id}/cancel`: cancel queued/running computation.
- `GET /api/examples`: paired immutable references.
- `POST /api/examples/{case_id}/runs`: create an independent rerun.
- `GET /api/results/{id}`: controlled English presentation of completed artifacts.
- `GET /api/results/{id}/assets/{name}`: whitelisted study artifacts.

States: `queued → running → completed | failed | cancelled`. A server restart marks
unfinished work `interrupted`, never `completed`. Work is not silently resumed
from an unknown stage. The pipeline manifest and numerical files determine the
result contract; a generated page alone is not proof of completion.

## Evidence layers

1. AP242 PMI-to-Face: semantic references and deterministic transfer bridge.
2. AAGNet labels: learned evidence, followed by geometric/topological MF gates.
3. AP242-to-QIF faces: audited geometric association, distinct from native IDs.
4. Characteristics: compare normalized type and face support. A shared face alone
   does not establish equivalence. Ambiguity remains explicitly unresolved.
5. CAPP: allowed operations, materialized source IDs and constraint audit.
6. SMS: final-operation empirical hypotheses and separately computed quantities.
7. Metrology: physical-scale predicted geometry, source characteristic identity
   and fit reliability flags.

`unified_evidence_graph.json` links design faces/PMI, manufacturing features, QIF
characteristics, operations, setups and datum frames. It complements the native
audits; it does not replace them or invent cross-standard identity.

## Archives

Archive directories are served through a read-only presentation layer. Controlled
English labels adapt the display; original files, source text, numbers and old
paths remain unchanged. New tasks write only below `outputs/runs`. When historical evidence is provisioned separately, its archive hashes are checked against the corresponding migration manifest.
