# OCPP TruthCheck AI

Can five minutes of charger readings warn us that a charging session might stop unexpectedly?

This Python course project uses Open Charge Point Protocol (OCPP) messages. Each minute, the dashboard scores the latest five minutes of readings. A sudden outage can happen without warning, so a low score cannot guarantee a successful charge.

## What is available on GitHub?

The main branch currently contains the project setup. The instructions below apply to the complete project once the model and dashboard branches are merged.

## Run the classroom demo

Use Python 3.9 or later. The saved models run without installing PyTorch. From the complete project folder, run

```sh
python3 main.py --open
```

On Windows, use `py main.py --open`. On macOS, you can also double-click `Start TruthCheck.command`.

The dashboard tries [port 8765](http://127.0.0.1:8765/) first, then ports 8766 through 8774 if needed. Use the address printed in the terminal. Keep it open while using the app and press Ctrl+C to stop.

To see the sliding window in action, enter seven one-minute readings. The model scores minutes 1–5, 2–6 and 3–7. Wait for the workbook controls to become active before importing a local Excel file. Check the summary for skipped log lines.

## Run the tests

```sh
python3 -m unittest -v
```

The complete suite has **35 checks** covering predictions, replay, timestamps, workbook parsing, threshold calculations and the local server. Tests build sample workbooks in memory and need no company files.

## Data and results

The classroom demo combines examples derived from [public OCPP logs](https://github.com/HivemindTechnologies/data-engineering-challenge) with simulated interruptions. These examples cannot establish accuracy on real outages.

| File | What it contains |
| --- | --- |
| `data/synthetic/experiment.json` | Public and simulated classroom examples |
| `checkpoints/experiment.json` | Optional private summary of the mixed-model experiment, excluded from Git |

Without the private summary, the threshold panel uses 38 classroom test examples. Keep workbooks, company logs and private results outside Git. Use the dependencies in `requirements.txt` only if you plan to retrain the models.
