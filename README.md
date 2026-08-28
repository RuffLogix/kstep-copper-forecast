# What Will This Copper Look Like Later?

Code, data, splits and run artefacts for the paper *"What Will This Copper Look Like Later?
Forecasting Surface Appearance and Rendering It as a PBR Material"*.

Teejuta Sriwaranon<sup>1</sup>, Borworntat Dendumrongkul<sup>1</sup>, Tanapat Chamted<sup>2</sup>,
Pizzanu Kanongchaiyos<sup>1,\*</sup>

<sup>1</sup> Department of Computer Engineering, Faculty of Engineering, Chulalongkorn University,
Bangkok, Thailand
<sup>2</sup> Faculty of Information Technology, King Mongkut's Institute of Technology Ladkrabang,
Bangkok, Thailand

<sup>\*</sup> Corresponding author: pizzanu@cp.eng.chula.ac.th

The pipeline takes a short fixed-camera observation of a real copper specimen, forecasts its
appearance K accelerated units ahead, and converts the forecast into standard
metallic-roughness PBR maps. Everything is evaluated **leave-one-recording-out**: training and
checkpoint selection use one copper recording, and the test set is the entire other recording
(a different specimen, day and condition), in both directions.

## Reproduce the paper in one command

```bash
pip install -r requirements.txt
./reproduce.sh
```

This regenerates every table, figure and numeric macro in the paper from the shipped run
artefacts into `paper_assets/` -- no GPU and no training needed. The script also rebuilds the
leave-one-recording-out splits from `data/` and re-runs the leakage audit on them, so the
held-out protocol is checked rather than asserted. Optional full re-runs (retraining, the
ablation, the rho diagnostic, the rendering evaluation, the greyscale check) are listed at the
end of `reproduce.sh`.

## Layout

```
data/                   two copper recordings as frames, plus manifest and noise diagnostics
                          rec02: specimen aged in an accelerated chamber
                          rec03: specimen oxidising in open air on a different day
runs_loro/              one directory per (model, direction): results.json, best.pt,
                        per-epoch metrics, and the held-out-set predictions (viz/test_preds.npz)
                        plus closed_form_ablation.json and rho_diagnostic.json
render_loro/            rendering evaluation outputs (render_metrics.json + example scenes)

make_loro_dataset.py    builds the leave-one-recording-out datasets from data/
audit_new_dataset.py    leakage and size audit (near-duplicates across splits, specimen
                        groups spanning splits, usable-window counts)
data.py                 frame-window dataset + window-consistent augmentation
models.py               all forecasters (patinanet, convlstm, predformer, horizonnet, affinergb)
train.py                training / evaluation driver
run_loro.sh             the exact 10-job training sweep behind Table 1
ablate_closed_form.py   context / transform-family / extrapolation-order sweep (Table 2)
diagnose_rho.py         susceptibility-map transfer diagnostic (Section 6)
make_rho_figure.py      Figure 4
make_longhorizon_figure.py
                        Figures 1-2: the forecast followed out to ~t+85 accelerated units,
                        where the change is visible (over the evaluated K=10 the specimen
                        moves ~1% of full scale), plus the out-of-gamut diagnostic behind
                        the long-range crossover
render_pbr.py           predicted frame -> patina / albedo / normal / roughness / metallic
run_rendering.py        renders forecasts vs. true futures, FLIP + LPIPS (Table 3)
backfill_state_mono.py  state-monotonicity verification without retraining
check_grayscale.py      shows the colour signal is load-bearing (the headline result does
                        not survive conversion to luminance)
make_pipeline_assets.py generates every table, figure and number from runs_loro/
metrics.py              metric implementations shared by training and rendering
prepare_data_v2.py      original video -> frames extraction (for provenance; the extracted
                        frames are already included under data/)
```

## Data

`data/` holds the two copper recordings as extracted frames (256 px, RGB), split
train / val / test *within* each recording; `make_loro_dataset.py` recombines them so that the
test split of each direction is the **whole** other recording. One step is one *accelerated
unit* (a fixed fraction of a recording's aging trajectory), never calendar time.
`data/diagnostics.json` records the per-recording noise calibration behind the foreground
threshold used by every metric.

## Notes

* All numbers in the paper derive from `runs_loro/` via `make_pipeline_assets.py`; the mapping
  from artefact to table is one function per table in that file.
* Checkpoints (`best.pt`) are included, so the rendering evaluation and the rho diagnostic can
  be re-run without retraining.
* Training is deterministic up to hardware (seed 0 throughout, see `run_loro.sh`).

Released under the MIT License; see `LICENSE`.
