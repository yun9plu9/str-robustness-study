# Systematic decoding errors under low illumination

## Research status

Exploratory post-hoc analysis, Stage 05.4.2.
No additional model inference.
Original predictions and database remain unchanged.

## Research question

How does insufficient visual information affect systematic
recognition errors, and how does the decoding mode influence
these errors in PARSeq?

## Experimental data

- LSTR: 6588 dark/lit image pairs.
- Q1: 1318 darkest images by mean brightness.
- Q2-Q5: 5270 retained images.
- For unexpected-zero analysis, references containing zero
  are excluded: 1292 Q1 and 5158 Q2-Q5 images.
- All PARSeq decoding modes use the same checkpoint.

## Unexpected zero predictions

An unexpected zero is a zero appearing in a prediction
when the reference contains no zero.

| Predictor | Q1 (%) | Q2-Q5 (%) |
|---|---:|---:|
| CRNN | 1.703 | 1.338 |
| TRBA | 27.167 | 2.927 |
| ABINet | 18.266 | 2.385 |
| PARSeq NAR | 26.858 | 3.024 |
| PARSeq AR | 45.898 | 3.451 |
| PARSeq AR+refinement | 45.898 | 3.509 |
| SVTRv2-S | 1.780 | 0.485 |

For PARSeq AR+refinement, excluding Q1 reduces the
unexpected-zero rate from 12.000% to 3.509%.

## Character preferences

The analysis covers 56 observed normalized characters.
Each character is evaluated only on references not
containing that character.

Under extreme darkness, digits become prominent among
frequently unexpected characters. After excluding Q1,
common letters dominate the top ranks.

Zero ranks first for PARSeq AR and AR+refinement in Q1.
After excluding Q1, it ranks fifth for AR+refinement.

## Consecutive zero sequences

Percentage of eligible predictions containing at least
two consecutive zeros:

| Predictor | Q1 (%) | Q2-Q5 (%) |
|---|---:|---:|
| CRNN | 0.000 | 0.271 |
| TRBA | 16.176 | 1.667 |
| ABINet | 3.870 | 0.465 |
| PARSeq NAR | 9.520 | 0.950 |
| PARSeq AR | 30.495 | 1.978 |
| PARSeq AR+refinement | 31.502 | 2.094 |
| SVTRv2-S | 0.310 | 0.136 |

On Q2-Q5, the number of repeated-zero predictions
increases from 49 (NAR) to 102 (AR) and 108 (AR+refinement).

Paired NAR-to-AR transitions:
- 66 new repeated-zero predictions.
- 13 removed repeated-zero predictions.
- Net increase: 53.

AR-to-refinement transitions:
- 9 new repeated-zero predictions.
- 3 removed repeated-zero predictions.
- Net increase: 6.

## Representative predictions

| Reference | NAR | AR | AR+refinement |
|---|---|---|---|
| pan | 10 | 100 | 200 |
| specials | 1 | 100 | 200 |
| world | 10 | 1000 | 1000 |
| further | 1 | 100 | 200 |
| malaysia | 10 | 1000 | 1000 |
| takoma | 1en | 1000 | 1000 |

These examples are from Q2-Q5.

## Architectural interpretation

PARSeq supports non-autoregressive decoding,
autoregressive decoding, and iterative refinement.

NAR does not condition character predictions on
previously predicted character tokens.

AR uses previous predicted tokens as decoder context.
An incorrect token can therefore influence subsequent
predictions.

Refinement uses the preceding predicted sequence as
context, masking the position being updated.

A plausible explanation is that weak visual evidence
allows learned sequence preferences to influence output.
Autoregressive conditioning may reinforce an initial
recognition error.

This explanation is a hypothesis, not a demonstrated
causal mechanism. The origin of specific numeric
templates such as 100, 200 and 1000 remains unknown.

## Literature and implementation

Bautista, D., Atienza, R. (2022).
Scene Text Recognition with Permuted Autoregressive
Sequence Models. ECCV.
https://arxiv.org/abs/2207.06966

Official implementation:
https://github.com/baudm/parseq

Decoder source:
https://github.com/baudm/parseq/blob/main/strhub/models/parseq/model.py

The public implementation must be checked against the
local experimental version before making detailed
implementation-specific claims.

## Limitations

- Exploratory analysis conducted after observing results.
- Mean brightness is not a direct readability measure.
- Character presence does not distinguish insertions
  from substitutions.
- No token probabilities or causal interventions.
- No statistical inference for the new diagnostics yet.
- Q1 exclusion is a post-hoc sensitivity decision.
- The mechanism behind specific numeric templates
  has not been established.

## Planned follow-up

1. Measure concentration of numeric output templates.
2. Compare first-character preservation across modes.
3. Analyze predicted sequence lengths.
4. Compare matched dark and normally illuminated images.
5. Quantify paired effects and uncertainty.

<!-- STAGE05_FINAL_NUMERIC_RESULTS -->

## Final results and conclusion

The final analysis uses 4803 matched LSTR image pairs
with alphabetic-only normalized references, excluding Q1.

A numeric error is an output consisting exclusively
of one or more digits.

### Numeric outputs among incorrect predictions

| Model | Lit (%) | Dark (%) | Multiple digits among dark numeric outputs (%) |
|---|---:|---:|---:|
| CRNN | 1.366 | 8.968 | 25.822 |
| TRBA | 1.520 | 11.884 | 77.500 |
| ABINet | 1.056 | 13.130 | 76.303 |
| PARSeq | 0.977 | 15.219 | 87.554 |
| SVTRv2-S | 0.317 | 5.425 | 20.455 |

All five models show a higher conditional proportion
of numeric errors under low illumination.

The proportion generally increases toward the darkest
brightness groups. The trend is not strictly monotonic
for every model.

CRNN and SVTRv2-S predominantly produce single-digit
numeric errors. TRBA, ABINet and PARSeq predominantly
produce multi-digit numeric errors.

### Paired statistical tests

Exact McNemar tests with Holm correction across nine
exploratory comparisons confirm an increase in the
unconditional numeric-output rate for all seven
predictors on the 4803 matched alphabetic references.

The conditional proportions among incorrect predictions
are descriptive and were not separately significance-tested.

For PARSeq, repeated-zero outputs were evaluated on
5158 dark images whose references contain no zero:

- NAR: 49 cases.
- AR: 102 cases.
- AR+refinement: 108 cases.

NAR to AR: +1.028 percentage points,
Holm-adjusted p = 2.15629e-9.

AR to refinement: +0.116 percentage points,
Holm-adjusted p = 0.145996; not significant.

Among the 66 new repeated-zero cases under AR,
all preserved the first NAR character, 65 preserved
an incorrect first character, and 53 became longer.

This is a selected subset, not a representative sample
of all recognition errors.

### Final interpretation

Visual degradation affects both recognition accuracy
and the composition of recognition errors.

Numeric-output errors are shared by all five evaluated
models, but their sequence structure differs.

Within PARSeq, autoregressive decoding increases
the frequency of repeated-zero errors despite improving
overall recognition accuracy.

These observations are consistent with an increased
influence of learned sequence preferences under weak
visual evidence. They do not establish the internal
mechanism or explain the origin of specific templates.

The findings are exploratory and restricted to the
evaluated models and LSTR dataset.

### Reproducibility

Script: `src/analysis_stage05/analyze_decoding_error_patterns.py`

Outputs:

- `results/analysis_stage05/decoding_errors/numeric_errors.csv`
- `results/analysis_stage05/decoding_errors/paired_tests.csv`
- `results/analysis_stage05/decoding_errors/numeric_error_patterns.png`
- `results/analysis_stage05/decoding_errors/numeric_error_patterns.svg`

No additional model inference was performed.
Original predictions and source data remain unchanged.

Status: analysis completed.
