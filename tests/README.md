# Tests by owner

- [evaluation](evaluation): V6 scoring, legacy grading/parser behavior, prompts, and result-table checks.
- [methods/grounding](methods/grounding): reflection routing, reasoning prompts, and grounding behavior.
- [methods/psii](methods/psii): demographic vectors, injection, collection, and smoke diagnostics.
- [infrastructure](infrastructure): persistence, provenance, and matrix-repair orchestration.
- [golden](golden): shared prompt fixtures used by evaluation tests.

Run `python -m pytest` from the repository root; `pytest.ini` limits discovery to this tree so archived tests are not collected. Tests requiring survey data, prepared inputs, torch, or regression fixtures need their corresponding environment. No legacy flat test-file aliases are maintained; use the grouped paths for targeted checks.
