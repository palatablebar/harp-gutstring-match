# Functional and Verification Specification

## Input Data Contract

Each gut-string candidate record (`GutStringRecord`) provides:

- `req_seq`: Non-negative canonical request sequence integer.
- `string_sku`: Unique catalog identifier (e.g., `GUT-O3-A4-0101`).
- `octave_band`: Integer octave register (`1` through `7`).
- `gauge_mm`: String diameter in millimeters (finite positive number).
- `working_tension_kg`: Target or measured string tension in kilograms (finite number; may contain sensor offset).
- `harmonic_decay_ms`: Acoustic sustain decay measure in milliseconds (finite number).
- `hall_humidity_pct`: Concert hall relative humidity percentage (`10.0` to `98.0`).
- `varnish_code`: Surface finish (`raw`, `light_oil`, `double_lacquer`).
- `lot_id`: Gut manufacturing batch identifier.
- `recorded_ts`: Bench test or inventory timestamp used for causal cutoff filtering.
- `relevance_label`: Pairing feedback target in `[0.0, 1.0]`.
- `active_flag` and `is_padding`: Boolean mask fields excluding discontinued or padded slots from computation.

## Behavioral Guarantees

1. **Causal Inventory Cutoff**: Any candidate with `recorded_ts > query.cutoff_ts` is excluded prior to normalization and scoring.
2. **Mask and Sentinel Isolation**: Records with `is_padding=True`, `active_flag=False`, or non-finite numeric fields (`NaN`, `inf`, `-inf`) never enter denominators, sums, Top-K rankings, or gradient accumulators.
3. **Zero-Variance and Empty-Octave Safety**: Octaves with zero samples or identical measurements yield finite zero-deviation outputs without division-by-zero failures.
4. **Six-Mode Ranking Parity**: Running `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` modes on the same dataset produces identical integer micro-score totals, identical Top-K SKU ordering (with canonical tie-breaking on `(octave_band, string_sku, req_seq)`), and identical post-step ranking weights.
5. **Brittle-Lot Quarantine**: Manufacturing lots whose humidity-adjusted tension stress exceeds policy bounds or outlier z-thresholds are quarantined and excluded from active recommendations.
6. **Transactional Persistence**:
   - SQLite operates in WAL mode (`PRAGMA journal_mode=WAL`) with `BEGIN IMMEDIATE` write locks.
   - Replaying the same `(batch_key, payload_hash)` returns an idempotent receipt without re-accumulating scores or gradients.
   - Reusing an existing `batch_key` with a different `payload_hash` raises a payload conflict error.
   - Submitting a stale `expected_epoch` raises an epoch conflict error.
   - Late batch withdrawal cleanly removes the exact integer score contribution of that batch.
   - Version rollback restores weights, epoch counter, and clears downstream staged buffers and drift state.
7. **Versioned Decay-Rule Isolation**:
   - Two registered harmonic-decay rules coexist: `decay_linear_v1` (legacy identity projection) and `decay_log_v2` (pilot natural-log projection of strictly positive decay measurements).
   - Every batch key is pinned to exactly one decay rule through `DecayRuleRegistry`; re-registering the same batch key under a different rule raises an error, so a ranking board can never mix two rule versions.
   - Each rule owns an isolated lane (slicer, normalizer, reducer, optimizer, risk gate, WAL ledger, epoch sequence). Activity in one lane never mutates the other.
   - `decay_log_v2` rejects non-finite or non-positive `harmonic_decay_ms` rather than producing undefined logarithms.
8. **Per-Version Six-Mode Parity and Reconciliation**:
   - Under either rule, `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` modes produce identical micro-score totals, Top-K ordering, and weights, including after shuffled arrival, padding, and out-of-bound humidity records are rejected.
   - Reducer aggregate totals, octave bucket sums, and per-entry scores must always reconcile exactly (`reconcile_totals()`); rollback purges orphaned entries and restores the board bit-identically to its pre-cutover snapshot.
   - A pristine replay of committed batches must match the live lane's exact micro-scores and Top-K ordering (`replay_lane_baseline`).
9. **Evidence-Based Cutover Gate**:
   - Promoting `decay_log_v2` over `decay_linear_v1` requires all hard gates to pass simultaneously: per-version six-mode parity, exact rollback reconciliation, dual-lane full-load elapsed and peak-memory within the configured budget ratios (default `1.10`, absorbing sub-millisecond measurement noise), and zero open v1 batches.
   - While any v1 batch is open the gate recommends staying on v1 to avoid forcing re-stringing of already stocked bass strings; every decision carries the observed ratios and explicit reasons.

## HTTP API Specification

- `GET /healthz`: Liveness and active epoch summary.
- `GET /routes`: Machine-readable catalog of registered HTTP endpoints.
- `POST /api/v1/strings/recommend`: Ingest a candidate batch, score and rank Top-K gut strings, optionally step ranking weights, and commit a ledger receipt.
- `GET /api/v1/strings/state`: Inspect active epoch, ranking weights, current Top-K snapshot, quarantined lots, and committed receipt counts.
- `POST /api/v1/strings/rollback`: Roll back to a target epoch and fence all downstream modules.
- `POST /api/v1/strings/parity`: Execute the six-mode parity audit on supplied or default concert-harp candidates.

### Versioned v2 API (dual-lane decay rules)

- `POST /api/v2/strings/recommend`: Score and rank a batch pinned to one `decay_rule` lane; cross-version rebinding of a batch key is rejected.
- `GET /api/v2/strings/lane?decay_rule=...`: Inspect a lane's epoch, weights, Top-K snapshot, quarantine set, and total reconciliation flag.
- `POST /api/v2/strings/rollback`: Roll back one lane to a target epoch without touching the other lane.
- `POST /api/v2/strings/parity`: Run the six-mode parity audit pinned to one decay-rule version.
- `POST /api/v2/strings/cutover-check`: Run all cutover gates and return the evidence-based switch decision.

## CLI Specification

- `python3 -m harp_gutstring_match demo`: Run an end-to-end concert-harp pairing recommendation demonstration and emit JSON.
- `python3 -m harp_gutstring_match bench --items 600 --batches 12`: Run a `tracemalloc`-instrumented benchmark reporting throughput, P95 latency (ms), and peak memory (KiB).
- `python3 -m harp_gutstring_match dual-bench --items 600 --batches 12`: Benchmark v1 and v2 decay lanes under identical full load and report elapsed/peak-memory ratios against the v1 baseline.
- `python3 -m harp_gutstring_match cutover-check`: Run parity, rollback reconciliation, performance, and open-batch gates; exit non-zero while the switch is blocked.
- `python3 -m harp_gutstring_match fault-replay`: Run the six-mode parity, idempotency, withdrawal, rollback fencing, and quarantine verification suite.
- `python3 -m harp_gutstring_match serve --host 0.0.0.0 --port 8000`: Start the standard-library threaded HTTP server.

## Phase-2 Scope Boundaries

- Multi-tenant authentication and role-based workshop access control are deferred to Phase-2.
- Distributed multi-writer consensus across remote SQLite instances is out of scope for Phase-1; single-node WAL concurrency is enforced via `BEGIN IMMEDIATE`.
