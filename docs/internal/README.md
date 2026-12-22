# Internal documentation

These records support repository maintenance and are not part of the published crate documentation.

The active engineering queue remains [`../work-log.md`](../work-log.md). User-facing contracts and
guidance remain in the parent directory: `architecture.md`, `correctness.md`, `performance.md`,
`environment-knobs.md`, and `output-resolution-policy.md`.

Most records here concern the former clipping engine, which is kept in the git tag
`archive/knn-clipping-engine`.

## Closed evidence

- [`clipping-engine-performance.md`](clipping-engine-performance.md): performance record of the
  clipping engine: measurements, decisions, and retired experiments.
- [`september-2026-optimization.md`](september-2026-optimization.md): nearest-only
  point location, redundant clipping metadata removal, counters, and rejected probes.
- [`code-quality-closeout.md`](code-quality-closeout.md): consolidated decisions, measurements,
  retained boundaries, and reopening conditions from the July 2026 layout and phase inventories.
- [`code-quality-plan.md`](code-quality-plan.md): complete QUAL-001 plan and final disposition.
- [`code-quality-baseline.md`](code-quality-baseline.md): source and counter baseline used by that
  pass.
- [`audit-triage.md`](audit-triage.md): closed correctness and safety audit.

## Plans and experiment records

- `point-api-plan.md` and `positive-edge-simplification-plan.md`: implemented API/design plans.
- `assembly-architecture-checklist.md`: retired assembly-driven architectural experiment queue.
- `kernel-optimization-experiment-log.md`: retained kernel measurements and rejection evidence.
- `kernel-optimization-brief.md` and `kernel-optimization-agent-prompt.md`: historical review
  instructions.
- `local-rebuild-trigger-hunt.md`: fixture-search record.
- `feature-api-wishlist.md`: unpromoted API ideas.

Larger uncommitted hypotheses and retired design ideas live under [`../research/`](../research/).
