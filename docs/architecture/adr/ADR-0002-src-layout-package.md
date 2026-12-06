# ADR-0002: src-layout Python package `esp_dti`

- Status: Accepted
- Date: 2026-12-06

## Context
The spec's suggested tree lists bare `src/common`, `src/molecular`, ... The spec
also says to modify the layout when requirements justify it.

## Decision
Use a proper installable src-layout package: `src/esp_dti/<subpackage>`. The
spec's areas become subpackages (`common`, `molecular`, `protein`, `datasets`,
`dti_blip`, `dti_gen`, `evaluation`, `integration`).

## Alternatives
- Bare `src/<area>` modules on sys.path: fragile imports, no clean install, name
  collisions with common words like `datasets`.

## Consequences
`pip install -e .` gives stable absolute imports (`from esp_dti.common ...`),
testable in isolation, no import-path hacks. Namespacing avoids collisions.
