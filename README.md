# Spark ALS evaluation demo

A recommender reports 0.21 RMSE. How many ratings did it actually predict? This lab trains a small model in local Spark and includes one unseen user in the holdout so the coverage question shows up in the output.

The [original 2017 Stony Brook notebook](https://github.com/arunrajansharma/NetflixPrize_Spark) trained RDD-based Spark ALS and evaluated predictions by joining them to the probe ratings. This Python port uses Spark's DataFrame ALS. It reports error and prediction coverage together, with a training-mean baseline on the same scored rows.

Read [A Better RMSE Needs the Same Test Set](https://www.learnwitharunrajan.com/blog/a-better-rmse-needs-the-same-test-set) for the illustrated walkthrough.

## Requirements

- Java 17, with `JAVA_HOME` pointing to that installation
- Python 3.11 or 3.12 and venv support
- Package index access on the first install. PySpark includes the local Spark distribution and is a large download.
- Permission for local Spark processes to communicate over loopback

## Run

Create a clean virtual environment in the project directory:

```sh
git clone https://github.com/arunrajanwork/spark-als-evaluation-demo.git
cd spark-als-evaluation-demo
python -m venv .venv
```

On macOS or Linux:

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python evaluate.py
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe evaluate.py
```

The local run should score 77 of 78 held-out rows. The additional row belongs to a user with no rating in training. One reference run printed:

```text
Held out: 78; scored: 77; coverage: 98.7%
Training mean baseline RMSE on scored rows: 1.1566
ALS RMSE on the same rows: 0.2103
```

Allow for small floating-point differences in the scores. The included fixture is synthetic, and the two preference groups are deliberately easy for a small factor model to learn. These scores cannot be compared with the original notebook or the Netflix Prize benchmark.

## Bring your own split

Give the script separate training and holdout CSV files with the columns, in order, `user,movie,rating`. IDs must be integers and ratings must be in the range 1 to 5. Each user/movie pair can appear once, in exactly one file.

```sh
python evaluate.py --train fixtures/train.csv --holdout fixtures/holdout.csv
```

The bundled CSV example scores one of two holdout rows. On the one scored row, the baseline had lower error than ALS in the verified run. This command reads already prepared ratings. It does not import the historic Netflix files or reproduce the original competition split. Holdout rows with unseen users or movies count against coverage and do not enter either RMSE.

## Follow the code

[synthetic_split, validate_split, and evaluate](evaluate.py) are the three passes. The first produces a reproducible fixture, the second rejects overlap, duplicates, and invalid ratings, and the third trains ALS and evaluates the baseline on the same scored rows. Spark runs locally rather than connecting to a cluster.
