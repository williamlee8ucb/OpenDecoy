# OpenDecoy
A sequential classification pipeline that detects whether a catcher’s pre-pitch glove presentation is genuine or a decoy intended to disrupt sign-stealing.

## Isolation Forest evaluation

Open `isolation_forest_evaluation.ipynb` and run its cells, or run:

```bash
python3 -m pip install -r evaluation_requirements.txt
python3 evaluate_isolation_forest.py --csv "test (1).csv"
```

The standalone evaluation uses pandas; the original Polars notebook is unchanged.
Notebook use additionally requires Jupyter/IPython in your notebook environment.

The evaluation trains on earlier games, holds out later games, and compares 24
context-model runs plus three velocity-only runs. It reports coverage and
missingness, parameter/seed sensitivity, score distributions, top-1% and top-5%
ranking overlap, training/scoring time, matrix/model size, and process peak RAM.
It exports pitch IDs and review plots in `evaluation_outputs/`; start with
`evaluation_outputs/report.md` and `evaluation_outputs/review_pitches.csv`.
There is no ground-truth performance metric or automatic best model selection.

The supplied CSV contains scalar glove velocity, not trajectories. To plot actual
trajectories of highly ranked pitches, provide frame data with columns
`pitch_id,time,glove_x,glove_y,glove_z`:

```bash
python3 evaluate_isolation_forest.py --trajectories frames.csv --output evaluation_with_tracks
```

Use consistent, documented coordinate units and reference frames. The script
sorts frames by numeric time and plots up to six of the top 20 reviewed pitches
with at least two valid timestamps. It preserves matching frames for review.
Keep manually annotated review CSVs separately: rerunning overwrites generated outputs.
