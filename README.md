# Production-Style Iris Classifier Workshop

This repository is a teaching project that demonstrates how a professional machine
learning project should be structured, run, and reviewed.

Current implemented training flow:
- Logistic regression baseline on Iris dataset
- Config-driven execution with Hydra
- Metrics logging with MLflow
- Command-line interface with Typer
- Pytest smoke tests

## Prerequisites

Install the following before starting:
- Python 3.11 or newer
- `pip` (usually included with Python)
- `git`

Verify your installation:

```bash
python --version
pip --version
git --version
```

## Create a Virtual Environment

From the repository root, create and activate a virtual environment.

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Windows (Command Prompt):

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies.
3. Run tests.
4. Run training.

```bash
pip install -r requirements.txt
python -m pytest -q
python -m src.train
```

## CLI Example

```bash
python -m src.cli train --disable-mlflow
python -m src.cli train --c 0.5 --max-iter 300
```

## Hydra Overrides

You can override config values directly from the command line:

```bash
python -m src.train logistic_regression.c=0.5 logistic_regression.max_iter=300
python -m src.train enable_mlflow=false
```

## Switching Models in Experiments

The pipeline uses a model factory, but only `logistic_regression` is currently
implemented. Other models are intentionally left as stubs for workshop exercises.

Current behavior:
- `model=logistic_regression`: runs training normally
- any other model value: raises a clear `not implemented yet` error

How to add a new model in a few lines:

1. Implement the model builder in its module under `src/models/`.
2. Add one entry to `MODEL_BUILDERS` in `src/models/factory.py`.
3. Add a config section in `configs/default.yaml` if it doesn't exist.
4. Run `python -m src.train model=<new_model_name>`.

Example (conceptual):

```bash
# after adding knn builder to MODEL_BUILDERS
python -m src.train model=knn knn.n_neighbors=5
```

## Remote MLflow Setup (Secure)

If your MLflow server is hosted at https://mlflow.talaatharb.net, configure it
through environment variables (recommended) instead of committing values to git.

PowerShell:

```powershell
$env:MLFLOW_TRACKING_URI="https://mlflow.talaatharb.net"
$env:MLFLOW_EXPERIMENT_NAME="iris-workshop"
```

Command Prompt:

```cmd
set MLFLOW_TRACKING_URI=https://mlflow.talaatharb.net
set MLFLOW_EXPERIMENT_NAME=iris-workshop
```

macOS/Linux:

```bash
export MLFLOW_TRACKING_URI="https://mlflow.talaatharb.net"
export MLFLOW_EXPERIMENT_NAME="iris-workshop"
```

Then run training as usual:

```bash
python -m src.train
```

## Push Results to MLflow

Yes, this should be in the README so participants can follow a standard workflow.

Minimal flow:

1. Configure MLflow server endpoint and experiment name.
2. Configure authentication variables (if your server requires auth).
3. Configure CA trust when using private/self-signed certificates.
4. Run training with MLflow enabled (enabled by default).
5. Open MLflow UI and confirm a new run was created.

PowerShell example:

```powershell
$env:MLFLOW_TRACKING_URI="https://mlflow.talaatharb.net"
$env:MLFLOW_EXPERIMENT_NAME="iris-workshop"
# Optional auth (if required by your server)
# $env:MLFLOW_TRACKING_USERNAME="<username>"
# $env:MLFLOW_TRACKING_PASSWORD="<password>"
# Optional private CA bundle
# $env:REQUESTS_CA_BUNDLE="C:\path\to\company-ca-bundle.pem"

python -m src.train
```

Command Prompt example:

```cmd
set MLFLOW_TRACKING_URI=https://mlflow.talaatharb.net
set MLFLOW_EXPERIMENT_NAME=iris-workshop
REM Optional auth
REM set MLFLOW_TRACKING_USERNAME=<username>
REM set MLFLOW_TRACKING_PASSWORD=<password>
REM Optional private CA bundle
REM set REQUESTS_CA_BUNDLE=C:\path\to\company-ca-bundle.pem

python -m src.train
```

macOS/Linux example:

```bash
export MLFLOW_TRACKING_URI="https://mlflow.talaatharb.net"
export MLFLOW_EXPERIMENT_NAME="iris-workshop"
# Optional auth
# export MLFLOW_TRACKING_USERNAME="<username>"
# export MLFLOW_TRACKING_PASSWORD="<password>"
# Optional private CA bundle
# export REQUESTS_CA_BUNDLE="/path/to/company-ca-bundle.pem"

python -m src.train
```

Expected result:

- Training prints model and metrics.
- A new run appears in the configured MLflow experiment.

Tip:

- To run locally without logging, use: `python -m src.train enable_mlflow=false`.

### Authentication Secrets (Do Not Commit)

Use only environment variables for credentials/tokens. Typical options:

- Basic auth:
  - MLFLOW_TRACKING_USERNAME
  - MLFLOW_TRACKING_PASSWORD
- Token auth (if your server/proxy supports it):
  - MLFLOW_TRACKING_TOKEN

Never put these in repository files, CI YAML, or committed configs.
Use local shell environment, OS secret manager, or GitLab CI/CD protected variables.

### TLS / Certificate Trust

Your server currently presents a certificate chain that is not trusted by default
in this environment (self-signed / private CA). Prefer one of these options:

1. Install your organization root/intermediate CA in the OS trust store.
2. Point Python requests to a CA bundle file.

PowerShell example:

```powershell
$env:REQUESTS_CA_BUNDLE="C:\path\to\company-ca-bundle.pem"
```

macOS/Linux example:

```bash
export REQUESTS_CA_BUNDLE="/path/to/company-ca-bundle.pem"
```

Last resort for local debugging only (not recommended):

```powershell
$env:MLFLOW_TRACKING_INSECURE_TLS="true"
```

Do not use insecure TLS mode in CI or production.

## Repository Layout

- `configs/`: Hydra configuration files
- `src/models/`: Model factories and wrappers
- `src/train.py`: Main training entrypoint
- `src/cli.py`: Workshop CLI commands
- `tests/`: Automated checks
- `docs/`: Architecture and workshop documentation

## Workshop Checklist

- Reproducibility: config values and random state are explicit
- Traceability: metrics are logged with MLflow
- Automation: tests can run in CI
- Maintainability: model setup isolated in dedicated module

## Current Scope

Only `logistic_regression` is implemented end-to-end.
`knn`, `svm`, and `random_forest` are stubs ready to be wired via `MODEL_BUILDERS`.
