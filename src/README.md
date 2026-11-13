# Shared execution harness

Keep invoking `python -m src.run`, `src.data`, and `src.score_v6` from the repository root. This folder owns common execution, condition dispatch, data access, prompts, persistence, and provenance. Method implementations and V6 scoring are linked to their canonical files under `methods/` and `evaluation/`.

Further separation of the dispatcher can happen method by method after the imported campaigns are reconciled. Do not create another scorer copy or duplicate the shared backend for each method.
