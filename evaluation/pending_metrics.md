# Pending metrics: population prior and person skill

## Population-prior floor

The branch documentation mentions 74.39% in-sample and 74.34% on held-out halves, while the paper draft uses a provisional 75.5%. No implementation producing those numbers was found in the imported branches. No number is selected here.

Commit a reproducible estimator with explicit training/evaluation splits, task-specific prediction rules, V6 scoring, and uncertainty before publishing the floor. Keep an oracle full-cohort estimate distinct from a floor fitted on other participants. Create implementation subfolders when there is code to place in them.

## Person skill

Implement the paper's prespecified skill definition after the population-prior floor is resolved. Record the floor, human-retest denominator, cohort, and aggregation. Do not label accuracy divided by human accuracy as a population-prior-adjusted person skill score.
