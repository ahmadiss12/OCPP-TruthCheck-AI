# TruthCheck experiment settings

Ahmad Ismail and Omar Beainy • Practice guide

A JSON file stores choices for a training run. Python reads the choices before training. The saved model contains the weights the network learned during training. Editing the settings alone does not change the dashboard.

## Choose a run

From the complete project folder, use Python 3.12 with PyTorch installed for training. The configuration check uses only standard Python.

| File | What it controls |
| --- | --- |
| `original.json` | Training on the first five readings of each classroom example |
| `sliding.json` | Training on windows throughout charging. The comparison also reads original.json for the original model. |
| `mixed.json` | Repeated training on classroom data and eligible field sessions, holding one field session out each time |

## What the numbers mean

| Setting | Default | Meaning |
| --- | --- | --- |
| experiment | original, sliding or mixed | Which training procedure to run |
| epochs | 15 | How many times training goes through the data. Validation picks the best epoch. |
| batch_size | 32 | Up to 32 examples per weight update |
| learning_rate | 0.025 | How large a step Adam takes when adjusting weights |
| seeds | [1, 2, 3] | Three starting points for training so we can see how much results vary |

The seeds control training. Charger assignments determine the split, and seed 56 controls the simulated scenarios. The five-minute window and dashboard alert threshold of 0.50 stay fixed.

## Try a change safely

Copy `configs/original.json` to `configs/practice.json`. Change only epochs from 15 to 5. Keep the experiment name original. Use double quotes and no trailing commas.

```sh
python3 -m src.experiment configs/practice.json --check
python3 -m src.experiment configs/practice.json
```

The first command checks the file. The second trains and prints the path to a new folder under `private/runs/`. Each run saves its settings and output there. Compare validation F1 for the same seeds. Avoid using test scores to choose settings. Five epochs can still select the same best epoch as fifteen.

## Run the supplied settings

```sh
python3 -m src.experiment configs/original.json
python3 -m src.experiment configs/sliding.json
python3 -m src.experiment configs/mixed.json --workbook "/path/to/approved-local.xlsx"
```

The mixed experiment needs a private workbook and saves aggregate counts. Keep the workbook and run folders local. No workbook is included. The dashboard continues to read the existing checkpoints.

The older commands `python3 main.py train`, `python3 -m src.compare` and `python3 -m src.mixed PATH` now read the respective default JSON files and still write to the dashboard checkpoints. Keep the supplied defaults intact for those commands. Use the separate practice command above for new settings.
