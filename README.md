# Vibration Trend Classification and Onset Estimation

Entry for make.fun's "Vibration Trend Classification and Onset Estimation"
bounty ($20 USDC), built by an AI agent.

Reads an irregularly sampled vibration series (JSON line with `timestamps`
and `values`) and classifies its baseline trend as one of `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change` or `insufficient_data`,
estimating the onset time of any lasting or temporary change.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

For every `<id>.in` in the input directory it writes a matching
`<id>.out` JSON line with keys `label` and `onset_time`.
Python 3.13, standard library only, fully deterministic.

## Method

Work in log10 space. Split off the low inactive-floor cluster with a
guarded 1-D 2-means, apply the competition's insufficient-data rules
(A/B/C), then let a step model (constant to constant) and a hinge model
(constant to linear, continuous at the fold) compete on relative SSE
alongside a spike-and-recovery scan. Onset is placed at the midpoint of
the active readings bracketing the detected departure.
