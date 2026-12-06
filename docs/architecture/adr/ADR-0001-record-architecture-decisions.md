# ADR-0001: Record architecture decisions

- Status: Accepted
- Date: 2026-12-06

## Context
The project spec (Parts II.5, XV) requires Architecture Decision Records so that
every major technical choice has a rationale, alternatives, limitations, and a
falsifier on record.

## Decision
Use lightweight Markdown ADRs in `docs/architecture/adr/`, numbered
`ADR-NNNN-title.md`. Each records: context, decision, alternatives, consequences,
and (where relevant) what evidence would reverse it. ADRs are append-only;
superseded ones are marked, not deleted.

## Consequences
Decisions are traceable and reviewable. Small overhead per decision.
