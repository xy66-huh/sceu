# SCEU

SCEU is a time-series forecasting project. Run commands from the repository root.

## Requirements

- Python 3.9 or a compatible version
- `uv` (recommended)
- Bash to run the experiment scripts

Create a virtual environment and install the dependencies:

```bash
uv venv
uv pip install -r requirements.txt
```

## Data

Place the required CSV files in `dataset/forecasting/`. For example, the NP dataset should be available as `dataset/forecasting/NP.csv`.

## Run experiments

Run the experiment scripts from the repository root. Replace `0` with the GPU index to use:

```bash
bash scripts/SCEU96.sh 0
bash scripts/SCEU168720.sh 0
```

To select datasets or forecast horizons, set `DATASETS` and `HORIZONS`. For example:

```bash
DATASETS="NP" HORIZONS="24" bash scripts/SCEU168720.sh 0
```

Set `SEED` to change the random seed and `OUTPUT_ROOT` to choose where results are saved. Existing results may be skipped when a matching report file is present.
