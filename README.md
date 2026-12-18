# Iris Classification — Git + DVC Demo

A small machine-learning project for learning Git and DVC.

## What it does
- Uses the Iris dataset (`data/iris.csv`, 150 rows).
- Trains a Random Forest classifier.
- Saves the trained model to `models/iris_model.joblib`.
- Writes evaluation metrics to `metrics.json`.

## Setup (Windows CMD)

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the training script

```cmd
python src\train.py
```

## Git + DVC practice

Initialize Git (if needed):

```cmd
git init
```

Initialize DVC:

```cmd
dvc init
```

Track the dataset:

```cmd
dvc add data\iris.csv
```

Commit the DVC pointer and ignore rules:

```cmd
git add data\iris.csv.dvc .gitignore .dvc
git commit -m "Track Iris dataset with DVC"
```

Note: `dvc add` creates `data/iris.csv.dvc` and adds the actual CSV to `.gitignore`.
The dataset itself is stored by DVC. To share it with another machine, configure a DVC remote
(e.g. a shared folder, S3, or Google Drive) and run `dvc push`.

## Project structure

```text
iris_dvc_demo/
├── data/
│   └── iris.csv
├── models/
├── src/
│   └── train.py
├── .gitignore
├── README.md
└── requirements.txt
```
