# When two trades become one and a ranking scores −1.4

[Run the checks](precision_checks.py) · [Alpaca PR](https://github.com/alpacahq/alpaca-py/pull/1027) · [CausalML PR](https://github.com/uber/causalml/pull/1580)

I used synthetic records to test two assumptions. Adding a different symbol should preserve existing trade IDs. Adding the same constant to every target should preserve a ranking score. Both assumptions failed during numerical conversion or aggregation.

## Alpaca · Can a missing ID change another symbol’s trades?

Two trades in AAA have the same time, size and price but different IDs. A third trade in BBB lacks an ID. The SDK’s trade objects keep the original integers. When pandas builds a single column for all three records, the missing entry can cause it to choose 64-bit floats.

| Two IDs in the source | Distinct IDs in the original frame | With the patch |
| --- | ---: | ---: |
| 42 and 43 | 2 | 2 |
| 2⁵³ and 2⁵³ + 1 | 1 | 2 |
| 2⁶³ − 2 and 2⁶³ − 1 | 1 | 2 |

At 2⁵³, a 64-bit float can represent the first number exactly but rounds its successor back to the same value. Deduplicating by ID would then discard a distinct trade. Casting the rounded values to integers cannot recover the missing bit.

The [proposed change](https://github.com/alpacahq/alpaca-py/pull/1027/files) rebuilds the affected column from the original records. It uses an object column when inferred floating IDs reach the precision boundary. The check makes no assumption about how often large or missing IDs occur in live data.

## Uber CausalML · How far can a reversed ranking move?

For targets [1, 2, 3] and predictions [3, 2, 1], normalized Gini was −1. Adding 10¹⁵ to each target changed the score to −1.4. The three shifted inputs were still distinct and exactly representable. The loss of precision occurred when the implementation subtracted nearly identical cumulative curves.

I checked each possible pair of rows. A correct ordering earns the absolute target gap, a reversal loses it, and a prediction tie contributes zero. Divide the sum by the total absolute gap. This direct calculation is slow on large samples but useful for checking four rows by hand.

The [proposed implementation](https://github.com/uber/causalml/pull/1580/files) counts the scores below and above each observation to obtain the same weights without enumerating every pair. I tested four target vectors, all 81 four-row combinations of scores drawn from {0, 1, 2}, and three target offsets.

| Target offset | Original mismatches | Patched mismatches |
| --- | ---: | ---: |
| 0 | 0 / 324 | 0 / 324 |
| 2⁵² | 254 / 324 | 0 / 324 |
| −2 | 243 / 324 | 0 / 324 |

For three of the four target vectors, subtracting two makes the sum zero. The original score is then undefined. The proposal uses the finite pairwise score for nonconstant zero-sum targets. That convention is explicitly open for review. These cases probe edge conditions and cannot estimate a production error rate.

## Reproduce

Run [precision_checks.py](precision_checks.py) in an environment with the indicated checkout on the Python import path. Each command only imports the package it checks. The script exits with status 1 on a mismatch and 0 on agreement.

| Command | Original | Proposed |
| --- | --- | --- |
| `python precision_checks.py trades` | [710c238](https://github.com/alpacahq/alpaca-py/commit/710c238386b8a394e58c7239348bb797082c8306) | [1c36034](https://github.com/dhiraj-satish-bhosale/alpaca-py/commit/1c3603487c5357890373e578d1ac4f765c63b905) |
| `python precision_checks.py gini` | [cb9a36c](https://github.com/uber/causalml/commit/cb9a36c2b6a9cb7389bd7d45592eca8bcc4f731f) | [8a1e9cc](https://github.com/dhiraj-satish-bhosale/causalml/commit/8a1e9ccc871504fd185ebf2ec71443378e0e3fbf) |

Tested on Windows with Python 3.12 and pandas 3.1.2. The ranking comparison used NumPy 2.5.5, scikit-learn 1.10.0 and absolute and relative tolerances of 10⁻¹². OpenAI Codex assisted with investigation, code, testing and writing. The linked PRs show current review status.
