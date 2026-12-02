# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
[u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08):
given an irregularly sampled vibration series, classify the underlying
trend (`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or
`insufficient_data`) and estimate the onset time of any lasting or
temporary change.

## Interface

`main.py` (Python 3 standard library only) reads one JSON case per `.in`
file (`{"timestamps": [...], "values": [...]}`) from `MAKEFUN_INPUT_DIR`
(default `/input`) and writes `{"label": ..., "onset_time": ...}` to the
matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`).

## Method

All analysis is in log-amplitude space, so multiplicative level shifts
become additive and the operating-level structure is preserved.

1. **Active/inactive split.** Low inactive (floor) readings are separated
   by candidate splits at large gaps in the sorted log-values; a split is
   accepted only when its high side contains a run of consecutive
   readings, so isolated high glitches cannot fake a floor. Lone low runs
   next to active readings are reclassified as glitches, and short low
   runs count as operating-level readings for the data-sufficiency rules.
2. **Insufficient-data rules.** Rule A (fewer than 15 active readings) and
   rule B (active span under 14 days) are applied on the rule-level active
   set; rule C (a clear upward departure only at the very end, with 2–5
   elevated readings and less than 7 days of confirmed post-onset span) is
   checked against the tail, with exceptions for restart transients,
   returns to an earlier high regime, and lone glitches.
3. **Glitch removal.** A reading is removed only when it deviates strongly
   from the medians on both sides and has no close-valued neighbour —
   glitches are isolated, while genuine excursions (spikes, step edges,
   transients) always have a supporting neighbour. Readings at a
   recurring level are protected as operating levels.
4. **Binning.** The cleaned series is binned in time; each bin's level is
   the upper operating level (1-D 2-means split, upper-cluster median),
   down-weighted when a bin sampled only the low operating level.
5. **Shape-constrained change search.** Step, sustained-rise (flat then
   line), and spike (up then back down) models are fitted to the bin
   levels by weighted least squares and compared against constant and
   drift nulls. Candidates must pass effect-size, t-statistic,
   improvement, confirmation-gate (enough active readings spanning
   enough days on both sides of the onset), recovery, elevated-cluster,
   restart-transient, cycle-recurrence, and overshoot checks. A
   fine-bin retry catches short spikes that coarse bins dilute.
6. **Onset refinement.** Step onsets are refined on raw points with
   abrupt/ramp candidates against a robust (Theil–Sen) pre-change
   baseline under a Huber-style cost; rise onsets blend a quadratic-hinge
   knot with a first-sustained-departure estimate; spike onsets use the
   first sustained reading above baseline. All costs are evaluated over a
   fixed point set so candidates stay comparable.

## Validation

- Kit dev examples: **8/8 pass** (`grade-local`: score 100, 100/100
  check points, regrade reproduced byte for byte).
- Synthetic suite (200 generated cases with known trends/onsets:
  irregular sampling, gaps, inactive floors, restart transients,
  operating levels, glitches, cycles, heavy-tailed correlated noise):
  **171/200 pass** the kit's judging rule (label correct and onset within
  ±4 days of the bracketing readings); label accuracy 192/200. The
  synthetic generator is deliberately harsher than the dev examples in
  places (two-stage and accelerating rises, weak spikes under strong
  cycles), so this is a lower bound on hidden-test performance.
- Edge cases: `n=4`, `n=30000` (dense step/rise/spike/no-change each
  solve in 0.5–0.7 s, inside the 1.2 s per-case cap), 3650-day spans,
  constant series, extreme magnitudes (1e-9 to 2e6), and determinism
  (repeated runs byte-identical) all verified.
