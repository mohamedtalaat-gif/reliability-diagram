# reliability-diagram

A web component that checks forecasts against what happened. It takes two kinds of file. For a **probability** (a classifier says 0.8 for an event that then happened or did not) it draws the reliability curve, splits the Brier score exactly into miscalibration, discrimination and uncertainty, and tests calibration by drawing outcomes from the forecasts. For an **interval** (a committee gives a mean and a standard deviation for a number that was then measured) it draws how often the measured value fell inside the central interval at each nominal level, the probability integral transform, the spread of the standardised errors, the CRPS, how the stated spread rises with the error, and the leave-one-group-out conformal correction of the interval. I wrote it to look at the predictions of a model for Kp,uu against the measurements that came back, from the numbers that were written down and without a second model standing between the reader and the file.

```html
<reliability-diagram src="forecasts.json"></reliability-diagram>

<script type="module" src="https://cdn.jsdelivr.net/gh/mohamedtalaat-gif/reliability-diagram@1.0.0/src/reliability-diagram.js"></script>
```

The demo in `demo/` shows two synthetic files (see Data and credits). It must be served over HTTP, because modules and `fetch` do not work from `file://`:

```bash
python3 -m http.server 8000   # then open http://localhost:8000/demo/
```

## What is shown

Nothing is fitted or predicted by the page for the forecasts themselves. The page checks the file, computes the quantities below from the numbers in it, and says in words what each one does and does not show.

### Probabilities

- **The reliability curve.** The observed frequency of the event against the forecast, drawn as the isotonic regression of the outcomes on the forecasts (pool adjacent violators, equal forecasts pooled). No bin size is chosen, so the curve does not change shape with a setting that was picked by eye. Perfect calibration is the dashed diagonal.
- **The split of the Brier score.** Brier = miscalibration (MCB) - discrimination (DSC) + uncertainty (UNC), exact for the isotonic fit, to rounding. UNC is the score of always forecasting the event rate, DSC is how much the best recalibration of the forecasts improves on that, MCB is how much the forecasts as given lose against that recalibration. The page also gives the log score (n/a, with a count, when a forecast of exactly 0 or 1 was wrong, since the score is then infinite).
- **The test of calibration.** Outcomes are drawn again, one for each forecast, with the probability the forecast states, and the miscalibration of each draw is computed in the same way. The p-value is (1 + the number of draws at least as miscalibrated as the real outcomes) / (draws + 1), so it is never 0 and never claims more than the number of draws allows. The shaded band is the middle 90% of the recalibration curves of the draws, at each forecast. The draws use a seeded generator (500 draws, seed 1 unless you say otherwise), so the same file gives the same p-value every time. It runs in slices so that the page stays responsive, and can be stopped.
- **The bins.** The binned view is given beside the curve, with the bins stated: equal width (the forecast 1 goes in the last bin) or equal count (cuts after every *n* / bins points in order of forecast, moved on so that equal forecasts are not split), with the Wilson interval of each bin's observed share. The expected calibration error is the sum over bins of (*n*b / *n*) times |observed - mean forecast|, and the largest bin gap is the maximum of that gap. Both depend on the bins; the curve above does not.
- **The forecast histogram.** How many forecasts fall in each 5% step, so that a bin or a stretch of the curve with few forecasts can be seen to have few.

### Intervals

- **The calibration curve.** At each nominal level from 5% to 95% in steps of 5%, the share of observed values with |observed - mean| <= z sd, z being the normal quantile of (1 + level) / 2, with the Wilson interval of that share. A forecast with the right spread lies on the diagonal.
- **One level in words.** The page picks a level (50%, 80%, 90%, 95% or 99%) and says whether the nominal level lies below, inside or above the Wilson interval of the observed share, and what each of those means for the stated spread.
- **The probability integral transform.** The normal distribution function of each standardised error, in ten equal bins. A calibrated forecast fills them evenly; the band is the normal approximation of a bin count at 95%. A U shape says the intervals are too narrow, a hump says too wide, a slope says a bias.
- **Scores.** The mean and root-mean-square standardised error (a mean away from 0 is a bias, with its standard error), the mean stated sd, the mean absolute error and the mean CRPS of the normal forecasts (the closed form).
- **Spread against error.** The Spearman correlation between the stated sd and the absolute error, with a percentile interval from a seeded bootstrap (200 resamples, seed 1 unless you say otherwise). It says whether the forecasts know which of their values are the harder ones.
- **Leave-one-group-out conformal correction.** When the file has two or more groups (rounds, batches, models), for each group the factor on the sd is taken from the standardised errors of all the other groups, and applied to that group, so that no group is corrected with its own errors. The table gives, for each group, the factor on the sd after the correction, the normal factor z it replaces, the share inside after the correction with its Wilson interval, and the pooled share. The rule for the factor is the one numpy calls `method="higher"` at the finite-sample level min(1, ceil((*n* + 1) level) / *n*): with *n* scores it takes the (need + 1)-th smallest, where need = ceil((*n* + 1) level), or the largest when need >= *n*. That is one rank above the plain split-conformal quantile, never below it, so the coverage guarantee of the plain rule holds. A test holds the page's quantile equal to `numpy.quantile(method="higher")` for 17 sizes and 5 levels.

## Attributes

| Attribute | Meaning | Default |
|---|---|---|
| `src` | URL of a JSON document (see below) | none |
| `group` | Name of a group of the file to show alone; empty for all points | all points |
| `bins` | Number of bins of the binned view, 1 to 50 | 10 |
| `mode` | `width` or `count`, how the bins are cut | `width` |
| `level` | Nominal level for an interval file: 0.5, 0.8, 0.9, 0.95 or 0.99 | 0.9 |
| `reps` | Draws of the test of calibration, or resamples of the spread bootstrap, 1 to 5000 | 500 for probabilities, 200 for intervals |
| `seed` | Seed of the generator, a whole number from 0 to 4294967295 | 1 |

An attribute that is not valid (a `bins` outside the range, a `mode` that is neither, a `group` that is not in the file) is reported above the picture together with what is shown instead. Nothing is substituted silently.

The card takes its colours and font from custom properties: `--rd-bg`, `--rd-text`, `--rd-muted`, `--rd-rule`, `--rd-accent`, `--rd-font`, and for the pictures `--rd-point`, `--rd-inside` and `--rd-outside`. The attribute `theme="light"` gives a light card. The pictures carry a sentence that says what they show, and everything that can be read from them can be read as text beside them.

## The document

Two shapes, chosen by `kind`. The lists have one entry for each forecast, in the same order.

```json
{
  "kind": "probability",
  "title": "Round 4 classifier",
  "event": "Kp,uu above 0.3",
  "forecast": [0.91, 0.12, 0.55],
  "outcome": [1, 0, 1],
  "group": { "label": "batch", "values": ["A", "A", "B"] }
}
```

```json
{
  "kind": "interval",
  "title": "Committee, Round 4",
  "unit": "log10 Kp,uu",
  "mean": [-0.31, 0.12, -0.05],
  "sd": [0.20, 0.35, 0.18],
  "observed": [-0.12, 0.52, -0.02],
  "group": { "label": "round", "values": ["1", "1", "2"] }
}
```

A forecast is a number from 0 to 1 and an outcome is the number 0 or 1. A `mean` and `observed` are finite numbers no larger than 1e9 in size, an `sd` is a finite number above 0. `title`, `event`, `unit` and the group `label` are text without control characters, up to 200 characters; a `group` gives a text for each forecast and has at most 30 distinct values.

The file is checked when it loads and the first three problems of each list are printed above the picture, with the list, the position and the reason. A document with a problem is refused whole: the picture is not drawn from a part of it. Nothing is repaired. Text where a number belongs, an infinite number, a forecast outside 0 to 1, an outcome that is not 0 or 1, a standard deviation of 0 or below, a list of the wrong length, an empty list, a field that belongs to the other kind, a field the format does not know, an error of more than 1e150 standard deviations and an inherited field (a document with only a prototype's `kind`) are each refused. The limits are 200,000 forecasts, 30 groups and 200 characters in any text; a file over a limit is refused, not cut. The list of problems stops at the first 100 and says so.

Warnings do not stop the picture and are shown above it: fewer than 30 forecasts in all, a group with fewer than 30, and, for probabilities, every outcome the same or every forecast the same number.

### From a table

`src/core.js` can build the document from CSV text, by the names of the columns of the table:

```js
import { reliabilityFromCsv, validateReliability } from 'reliability-diagram/core';

const doc = reliabilityFromCsv(csvText, { kind: 'probability', forecast: 'p_high', outcome: 'is_high', group: 'batch', event: 'Kp,uu above 0.3' });
const { ok, errors, warnings } = validateReliability(doc);
```

For an interval file the columns are `mean`, `sd` and `observed`. Quoted fields, doubled quotes, CRLF line ends and a leading byte-order mark are read. A cell has to be a number in the plain sense (a sign, digits, a decimal point, an exponent), with spaces around it allowed; `NaN`, `Infinity` and `0x10` are refused. No cell may be empty, since a forecast cannot be checked without what happened: drop the row. A missing column, a column named twice, a quote that is never closed, a row of the wrong length and a cell that is not a number are each a `RangeError` that names the line.

## What the numbers do not say

- A p-value above 0.05 on the test of calibration does not show that the forecasts are calibrated. With few forecasts only a large miscalibration shows, and the page says so next to the result. A p-value below 0.05 is evidence against calibration, and not a measure of how large the miscalibration is: that is the MCB and the curve.
- The band is pointwise. It says where the curve of a calibrated forecaster would lie at each forecast; it does not say the whole curve will stay inside it.
- The expected calibration error and the largest bin gap depend on the bins. They are given because they are usual, and the bins are stated beside them. For a comparison between two files, use the same bins, or use the MCB.
- Good calibration is necessary for a useful forecast, not sufficient. A forecaster that always says the event rate is calibrated and tells nothing (its DSC is 0). An interval that is very wide covers well and says little; the mean stated sd and the CRPS are there for that.
- Coverage that matches its level in a pooled file can hide groups that do not match. Look at each group.
- A Wilson interval of 71% to 79% is the uncertainty from the number of forecasts only. It does not cover a shift between the forecasts and the measurements that comes from how the measurements were made.
- The conformal correction repairs a spread that is wrong in the same way for every group. When one group behaves differently from the rest (a round that was selected differently, a new kind of compound), the groups are not exchangeable, and the correction does not repair that. The table shows each group's coverage after the correction, so the groups it did not repair are visible.
- The correlation of spread and error says nothing about the size of the error. A spread that ranks the errors well can still be too narrow in every case.
- A group of fewer than 30 forecasts gets a warning, and its interval is wide for the reason it is wide.

## Script access

```js
const el = document.querySelector('reliability-diagram');
el.addEventListener('reliability-diagram-change', (e) => console.log(e.detail));   // the state, after any change
el.addEventListener('reliability-diagram-check', (e) => console.log(e.detail));    // the result of the test or the bootstrap, when it finishes
el.setData(doc);                                     // a document; refused whole if it has problems
el.set({ group: 'batch B', bins: 15, mode: 'count', level: 0.95, reps: 2000, seed: 7 });
el.getState();                                       // kind, group, bins, mode, level, reps, seed, summary, check, warnings, provenance
el.runCheck();                                       // start (or restart) the resampling of the group that is shown
el.stopCheck();                                      // stop one that is running; nothing is kept of it
el.getCheck();                                       // { status, progress, result, group } or null
el.record();                                         // the record of what is shown (below)
```

`set()` checks every value before it changes anything: a group that is not in the file, a `bins` outside 1 to 50, a `mode` that is neither, a `level` that is not one of the five, a `reps` outside 1 to 5000, a `seed` that is not a whole number in range or a setting it does not know raises a `RangeError` and leaves the view as it was.

`src/core.js` holds the calculation without any DOM, so it runs in Node (`npm install github:mohamedtalaat-gif/reliability-diagram#1.0.0`):

```js
import { validateReliability, buildData, corp, binned, bandRun, coverage, leaveOneGroupOut, spreadError } from 'reliability-diagram/core';

const { ok, errors, doc } = validateReliability(JSON.parse(text));
if (ok) {
  const data = buildData(doc);
  if (doc.kind === 'probability') {
    const c = corp(data);                                      // n, brier, mcb, dsc, unc and the fitted curve
    console.log(c.brier, c.mcb - c.dsc + c.unc);               // equal to rounding
    console.log(bandRun(data, { reps: 500, seed: 1 }).pValue); // the test of calibration
  } else {
    console.log(coverage(data, 0.9));                          // { k, n, observed, lo, hi, ... }
    if (data.groups) console.log(leaveOneGroupOut(data, 0.9).pooled);
  }
}
```

## The record of what is shown

`record()`, `provenance(doc)` in `core.js` and the panel "Record of what is shown" under the picture give the same record: the version, the SHA-256 of the checked document as canonical text (keys sorted, numbers as JavaScript writes them), the counts, and the SHA-256 of the rules the page follows (the isotonic fit, how the test is drawn and its p-value, the bins, the coverage rule, the transform, the spread bootstrap, the exact conformal rule, the limits). The record has no date and no machine in it on purpose: the same file and version give the same two hashes in Node and in the browser, and a change to a rule changes the second one. The SHA-256 is written out in `src/sha256.js` so that it is synchronous in both places; a test compares it with the published vectors across block boundaries.

## Tests

`npm test` runs `scripts/check-test-count.mjs`, which does two things in one command. It runs every file in `test/` and counts the `test(` calls it finds in them. The count has to equal the number the runner reports as run and as passed, since `node --test` alone accepts a test that never registers, for instance one inside a condition that is false. A skipped or todo test fails the check, and so does a count below the floor in `package.json`, so a test cannot disappear unnoticed. Raise the floor when tests are added. There are 134.

- **Other people's code as the reference.** `scripts/make-reference-values.py` computes, with numpy, scipy, scikit-learn and statsmodels (versions written into the file), the values the page has to equal, from a seeded synthetic set: `erfc` and the normal distribution and quantile functions (to 1e-13 relative, out to the far tail), Wilson intervals, Spearman correlations with ties, the isotonic fit and the Brier decomposition, the CRPS (against numerical integration of its definition), the conformal quantile for 17 sizes and 5 levels, and the coverage and the leave-one-group-out table. The page's own arithmetic is never checked against itself. The coverage at 90 and 95 percent is also held equal, count for count, to the formulas of the calibration code of BrainPermit (Wilson at z = 1.96), pooled and for each group.
- **Hand-worked cases and identities.** Brier = MCB - DSC + UNC, bounds, monotone curves, and the Wilson ends as roots of their defining equation, over every *n* up to 120 and every *k*.
- **Hostile input.** `test/hostile.json` holds 84 documents (a file that is not an object, a missing or unknown `kind`, text where a number belongs, `NaN` and the infinities, a forecast above 1 or below 0, an outcome of 2 or 0.5, an sd of 0, below 0 or beyond the size limit, an error of more than 1e150 standard deviations, lists of different length, a field of the other kind, `__proto__` as a field, control characters and spaces at the ends of texts, a group value that is a number, null or empty, more than 30 groups) that must each be refused whole with a message that names the place and the reason, never with another kind of error. Every message has to be a plain sentence, with no `[object Object]`, `undefined` or `NaN` left over from a template. Markup in a title or an event name is accepted as text and kept as text, and a test checks that it is escaped everywhere it reaches the drawing.
- **Seeded fuzz.** 400 random probability sets and 400 random interval sets (ties, one value, only 0 and 1, huge and tiny scales, errors of 50 sd) go through every calculation and the drawing, and every result is finite and equal to a count done directly. 1,500 random score lists give the conformal quantile that counting names. Random garbage never makes the validator or the CSV reader throw anything but a `RangeError`. The seeds are fixed, so a failure repeats.
- **Resampling by an independent copy.** The p-value and the band of the test, and the percentile interval of the spread bootstrap, are recomputed in the test from the stated procedure with the seeded generator, and must equal the page's.
- **The drawing** is plain functions from numbers to SVG text (`src/draw.js`): tests check that no number that is not finite reaches the drawing, that every point is inside the plot area, that the whiskers run from the lower to the upper Wilson end, that each bin dot sits at its mean forecast and observed share, that the band is one closed shape, and that the bars of the histogram fill the plot.
- **Budgets.** The code shipped to the page is 89,755 bytes (28,182 gzipped) and a test fails above 95,000 (30,000 gzipped); the demo data have their own limits. A file at the limits (200,000 forecasts) is checked, compiled, fitted, drawn and given a resample within stated times (on the machine that wrote them, about 22 ms to check and compile, 39 ms for the curve and the bins and 72 ms for one resample of the spread bootstrap). Nothing is loaded from another origin and nothing is stored: a test finds no remote import, `fetch`, script, storage, cookie or beacon in the code.
- **Faults.** To see whether the tests would notice a mistake, I changed the code in 76 ways by hand (a boundary of the forecast check, the interpolation and the position of the percentile, the cut position of equal-count bins, a one-sided band, the last point of a resample never drawn, the edge of the conformal correction, a padded number refused, a whisker of no length, a band that is not closed, the width of a bar, and others) and ran the tests on each copy. Each of the 76 was caught.

The one thing none of this decides is whether your forecasts are good. The tests show that the page computes what it says it computes, from the numbers in the file.

## Data and credits

The two files in `demo/` are synthetic: seeded draws made by `scripts/make-demo.mjs` (seed 20261211), rebuilt by a test and required to equal the files byte for byte. Nothing in them comes from a laboratory, and a test checks that no name or identifier of anything real is in them. They are made to show what the page is for:

- `probability.json`: a classifier that is too sure of itself, with 1,500 forecasts in three batches. The test of calibration rejects batches A and B (p = 0.002, no draw out of 500 as miscalibrated as the real outcomes) and does not reject batch C (p = 0.42), whose forecasts were drawn calibrated.
- `interval.json`: a committee whose intervals are too narrow, with 420 forecasts in four rounds. At the nominal 90% level 317 of 420 (75.5%, Wilson interval 71.1% to 79.3%) fall inside. After the leave-one-group-out correction 382 of 420 (91.0%, 87.8% to 93.3%) do, and the stated spread rises with the error (Spearman 0.33, interval 0.26 to 0.42).

The methods are not mine. The reliability curve by isotonic regression and the split of the score follow Dimitriadis, Gneiting and Jordan, "Stable reliability diagrams for probabilistic classifiers" (PNAS, 2021). The Brier score is Brier (1950) and the decomposition into the three parts is Murphy's (1973). The Wilson interval is Wilson (1927). The CRPS is the proper score of Gneiting and Raftery (2007), and the probability integral transform check is that of Diebold, Gunther and Tay (1998). The expected calibration error is that of Naeini, Cooper and Hauskrecht (2015). The conformal correction is split-conformal prediction (Vovk, Gammerman and Shafer, 2005; Lei and colleagues, 2018), applied across groups. The reference values come from numpy, scipy, scikit-learn and statsmodels.

## Licence

MIT. Copyright (c) 2026 Muhammad Talaat.
