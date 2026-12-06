# ADR-0003: Core stays torch-free; ML deps are optional extras

- Status: Accepted
- Date: 2026-12-06

## Context
Part III mandates that a fresh CPU-only environment install and run core
functionality without CUDA or forced heavy dependencies.

## Decision
`esp_dti.common` and `esp_dti.integration.interfaces` import only stdlib + numpy
+ pyyaml. torch/rdkit/sklearn/biopython are optional extras (`ml-cpu`, `gpu`,
`research`). torch is imported lazily, only when a tensor op is requested.

## Consequences
The foundation (config, device management, manifests, data contracts) installs
and tests on any CPU box; verified by a 20-test CPU suite passing with no torch
installed. Model code that needs torch declares it and fails with a clear error
if absent.
