# Concert-Harp Gut-String Matching Architecture Design

## System Overview

`harp_gutstring_match` is a pure Python 3.11 search and recommendation ranking engine built for concert-harp luthiers and stringing workshops. When replacing natural gut strings across octaves 1 through 5 (or tuning hybrid upper-bass registers), matching a candidate string requires balancing working tension (kg), string gauge (mm), harmonic sustain decay (ms), hall relative humidity (%), and varnish finish while keeping recommendations reproducible regardless of how candidate batches are partitioned, reordered, sharded, or padded.

## Module Architecture and Dependency Direction

The codebase is organized into eight physically isolated subpackages under `src/harp_gutstring_match/`, linked strictly as a directed acyclic graph:

1. `string_pool_slice`: Candidate intake, causal inventory cutoff enforcement, padding and discontinued-item mask isolation, non-finite sentinel rejection, and canonical `(octave_band, string_sku, req_seq)` shard routing.
2. `tension_pitch_norm`: Median-centered offset-invariant standardization for working tension and harmonic decay, with zero-variance and empty-octave safe guards and epoch-fenced reference profiles.
3. `octave_shard_sum`: Fixed-point integer (`10^12` micro-score units) associative candidate score and feature reduction, deterministic canonical tie-breaking Top-K ranking, exact late-set retraction, and invariant `reconcile_totals()` / orphan-purge rollback guarantees.
4. `timbre_rank_step`: Listwise normalized ranking-weight micro-batch gradient accumulator with norm clipping, step-decay schedule, optimistic epoch fencing, and atomic staged-buffer purge on rollback.
5. `snap_risk_gate`: Cross-batch high-humidity break-risk drift monitor, overflow/underflow-safe normalized shard weighting, brittle-lot quarantine, and epoch-fenced acoustic policy state.
6. `harp_ckpt_ledger`: SQLite WAL persistence ledger (`harp_epochs`, `string_rank_receipts`, `withdrawn_sets`) using `BEGIN IMMEDIATE` write locks, optimistic epoch validation, idempotent replay vs payload-conflict checks, late batch withdrawal, and version rollback.
7. `string_parity_audit`: Six-mode execution parity verifier (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), per-decay-rule parity, rollback and withdrawal fault-replay harness, single-lane and dual-lane `tracemalloc` O(N) memory benchmark runners.
8. `decay_rule_registry`: Versioned harmonic-decay rule registry (`decay_linear_v1` identity vs `decay_log_v2` natural-log projection), per-batch version routing table that forbids cross-version rebinding, exact lane reconciliation, and the evidence-based `CutoverEvaluator` switch gate. `versioned_pipeline.VersionedHarpPipeline` composes one isolated `_RuleLane` per rule on top of subpackages 1–7.

Top-level entrypoints (`pipeline.py`, `versioned_pipeline.py`, `http_api.py`, `cli.py`, `__main__.py`) orchestrate the subpackages without circular imports.

## Numerical Determinism and State Consistency

- **Batch and Permutation Invariance**: Candidate scores and staged gradient updates are mapped into exact arbitrary-precision integer micro-units (`10^12` scale). Because integer addition is strictly commutative and associative, identical candidate pools produce bit-identical total scores, Top-K rankings, and weight updates across single-item, micro-batch, full-batch, shuffled, sharded, and padded execution modes.
- **Offset Invariance**: Standardization centers every tension and harmonic-decay vector around its high-precision `Decimal` median before computing dispersion, avoiding precision collapse when telemetry sensors carry large baseline offsets (such as `+1e9`).
- **Safe Normalization and Risk Weighting**: Listwise score probabilities and shard risk weights shift raw logits by the group maximum before exponentiation, preventing overflow or underflow on extreme input magnitudes.
- **Atomic Cross-Module Rollback Fencing**: Rolling back the SQLite WAL ledger to an earlier epoch atomically resets downstream reference profiles in `tension_pitch_norm`, score accumulators in `octave_shard_sum`, staged micro-gradients and weights in `timbre_rank_step`, and drift/quarantine records in `snap_risk_gate`. The reducer additionally purges any entry whose batch bookkeeping row no longer exists and exposes `reconcile_totals()` so octave bucket sums, aggregate totals, and per-entry scores can be proven identical to the pre-cutover snapshot after rollback.
- **Versioned Rule Lanes and Cutover Safety**: The decay-rule registry binds each batch key to exactly one rule version for its whole lifetime. v1 and v2 run on independent lanes with separate epoch sequences and WAL ledgers, so new/old manufacturing lots can be processed concurrently without a board mixing two scoring implementations. A cutover is permitted only when per-version six-mode parity is exact, rollback returns a bit-identical board, dual-lane full-load elapsed and peak memory stay within the configured budget (default 1.10x to absorb scheduling noise), and no v1 batch remains open — protecting already-stocked bass strings from forced re-stringing.

## Phase-2 Evolution Hooks

The current release establishes the core single-node deterministic ranking kernel. The following neutral extension boundaries are intentionally left for Phase-2 work:

- **Multi-Instrument Soundboard Acoustic Profiles**: `AcousticQuery` carries a `harp_model` identifier; Phase-2 can attach per-model bridge impedance curves without altering the core fixed-point score reducer contract.
- **Asynchronous Cross-Workshop Shard Replication**: `harp_ckpt_ledger` records deterministic `payload_hash` and `epoch_id` transitions suitable for log shipping to read-only workshop replicas in a future distributed deployment.
- **Seasonal Humidity Drift Forecasting**: `SnapRiskGate` currently tracks per-epoch mean stress drift; Phase-2 can plug a multi-week seasonal humidity curve into the policy threshold hook.
