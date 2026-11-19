"""⛔ GATE — grader validation before any model call.

Reproduces the paper's Table 2 numbers from the authors' own formatted CSVs
using OUR metric implementation (src/metric.py):

    human test-retest (wave4 vs wave1_3)      expect ≈ 81.72
    GPT-4.1-mini text persona (llm vs wave1_3) expect ≈ 71.72
    random uniform baseline                    expect ≈ 59.17 (theirs unseeded; ±1 pt)

Exits non-zero if any number is off by more than 1 point.
"""

import pathlib
import sys

sys.path.insert(0, str(next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())))

from src import metric

RAW = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file()) / "data" / "raw"
CSV_DIR = RAW / "LLM_simulation_results" / "GPT4.1-mini-simulation-llm-vs-human"

EXPECT = {"test-retest": 81.72, "llm": 71.72, "random": 59.17}
TOL = 1.0


def main() -> int:
    truth = metric.load_formatted_csv(CSV_DIR / "responses_wave1_3_formatted.csv")
    wave4 = metric.load_formatted_csv(CSV_DIR / "responses_wave4_formatted.csv")
    llm = metric.load_formatted_csv(CSV_DIR / "responses_llm_imputed_formatted.csv")

    thresholds = metric.decile_thresholds(truth)
    truth, wave4, llm = (metric.apply_decile_transform(df, thresholds) for df in (truth, wave4, llm))

    # Authors' protocol: a cell counts only if present in all three frames.
    truth_m, wave4_m, llm_m = metric.mask_to_common(truth, wave4, llm)
    rand = metric.random_baseline(truth_m, seed=42)
    _, rand_m = metric.mask_to_common(truth_m, rand)  # inherit truth's mask

    got = {
        "test-retest": 100 * metric.headline_accuracy(wave4_m, truth_m),
        "llm": 100 * metric.headline_accuracy(llm_m, truth_m),
        "random": 100 * metric.headline_accuracy(rand_m, truth_m),
    }

    ok = True
    print(f"{'comparison':<14} {'ours':>8} {'paper':>8} {'diff':>7}")
    for k, exp in EXPECT.items():
        diff = got[k] - exp
        flag = "OK" if abs(diff) <= TOL else "FAIL"
        ok &= abs(diff) <= TOL
        print(f"{k:<14} {got[k]:>7.2f}% {exp:>7.2f}% {diff:>+6.2f}  {flag}")

    print("\nGATE " + ("PASSED — grader reproduces the paper's numbers." if ok else "FAILED — fix src/metric.py before writing model code."))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
