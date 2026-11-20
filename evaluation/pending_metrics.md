# Pending metrics: population prior and person skill

## Population-prior floor

Implemented in [population_prior/](population_prior/README.md) (imported from `origin/pipeline/matrix-fix-reruns`, commit `251273e`). The item-median floor scores 75.53 [75.22, 75.83] under V6. The full-cohort median and the leave-one-out median (fitted on the other 2,057 people) give the same score, and both are reported. The earlier 74.39% figure is the mode variant.

The per-task comparison with twins mixes campaigns and reads some Summary inputs from outside the repository; see that README before citing it as a matched comparison.

## Person skill

Implement the paper's prespecified skill definition after the population-prior floor is resolved. Record the floor, human-retest denominator, cohort, and aggregation. Do not label accuracy divided by human accuracy as a population-prior-adjusted person skill score.
