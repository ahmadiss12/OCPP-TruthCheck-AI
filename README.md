# OCPP TruthCheck AI

Can a few minutes of charger readings warn us that a charging session might stop unexpectedly?

This Python course project uses Open Charge Point Protocol (OCPP) messages. Each minute, the app looks at the latest five minutes of readings and updates a risk score. A sudden outage can happen without warning. A score is an estimate, not a diagnosis.

## Project status

The initial setup contains the package structure, training dependency and contribution guide. The model and dashboard will arrive in separate pull requests. Run the commands below once both are merged.

## Run the classroom demo

From the repository root with Python 3 installed, run

```sh
python3 -m unittest -v
python3 main.py --open
```

Stop the local server with Ctrl+C. The demo uses saved weights. To retrain the neural network, install the dependencies in requirements.txt in a virtual environment.

## Data and evaluation

The demo combines examples derived from [public OCPP logs](https://github.com/HivemindTechnologies/data-engineering-challenge) with simulated interruptions. Simulated examples let us check how the code behaves under known conditions. They cannot establish accuracy on real outages.

Keep every window from a session in the same split during evaluation. Compare missed interruptions and false alarms when choosing a threshold.

See [the contribution guide](CONTRIBUTING.md) for the branch plan and data policy.
