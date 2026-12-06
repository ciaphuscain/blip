# ADR-0004: Centralized device management, no silent GPU fallback

- Status: Accepted
- Date: 2026-12-06

## Context
Part III requires one codebase for CPU+GPU, no hardcoded devices, no
unconditional `.cuda()`, and clear errors when a requested GPU is unavailable.

## Decision
All device selection goes through `esp_dti.common.device.resolve_device`
(`auto|cpu|cuda|cuda:<idx>|mps`). A GPU request with no GPU raises a clear,
actionable RuntimeError rather than falling back to CPU silently. Every run
manifest records the resolved device + hardware.

## Alternatives
- Silent fallback to CPU: hides misconfiguration; experiments run on the wrong
  device unnoticed. Rejected.

## Consequences
Device bugs surface immediately; provenance is captured. CPU/GPU results are not
required to be bit-identical (documented tolerance in tests, later milestones).
