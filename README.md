# SCEU

## Usage

Copy the contents of this directory into the root directory of the DAG/TFB benchmark project.

Run SCEU on GPU 0:

```bash
bash scripts/SCEU.sh 0
```

Run a comparison model:

```bash
bash scripts/DAG.sh
bash scripts/TimeXer.sh
bash scripts/TFT.sh
bash scripts/TiDE.sh
bash scripts/DUET.sh
bash scripts/CrossLinear.sh
bash scripts/PatchTST.sh
```

Each script contains complete `python ./scripts/run_benchmark.py ...` commands. To use another GPU, change the corresponding `--gpus` argument in the script. Results are written to the directory specified by `--save-path`.
