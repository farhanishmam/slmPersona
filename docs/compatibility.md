# Compatibility migration still pending

The repository has canonical method ownership, but many execution paths still use the original flat layout. Symlinks preserve those paths while methods are integrated progressively. They are not independent implementations and should not be edited as separate copies.

| Legacy surface | Canonical owner | Remaining work before retiring links |
|---|---|---|
| Flat `scripts/*.py` | Purpose-specific script folders and `methods/psii/scripts` | Update active Python imports, test loaders, deployment calls, and documentation; preserve a legacy route for frozen notebooks |
| `src.psii`, `src.reflect`, `src.route` | Method implementations | Migrate dispatcher/imports and deployment whitelist together |
| `src.score_v6`, `src.v6_core` | `evaluation/scoring` | Migrate CLI/import callers and ensure one frozen scoring core |
| Root `results/` | Method, analysis, and historical result folders | Replace implicit path discovery with explicit registered run/artifact selection |
| Root `repair/` | `archive/matrix_repair` | Update repair utilities and deployment bundle paths |
| `prompts/grounding/` | `methods/grounding/prompts` | Update prompt loader and deployment assets together |
| `notebooks/colab/cli/` | `scripts/runtime/colab` | Preserve original notebook instructions or supply an explicit legacy environment |

For each migration, locate callers, update them, run targeted tests and command checks, verify the staged deployment bundle, and only then remove unused links. The current organization audit verifies links and imported source identities; it does not prove all old callers have been eliminated.

Execution compatibility and scientific comparability are separate issues. Imported campaigns still have documented differences in cohort, environment, elicitation, and quality status; see the experiment registry and method READMEs.
