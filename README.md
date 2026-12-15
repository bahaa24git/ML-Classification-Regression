# Machine learning project workspace

The three training modules use the original datasets in `datasets/` and write fitted models to `models/`. The [review plan](reports/roadmap.md) explains the methodology. The provided course PDF limits AI assistance to explanations for graded work. Check with the course staff before using the generated implementation for assessment.

The concrete and flower artifacts have been verified against their saved evaluations. The current ArSAS artifacts and results are provisional. The audit confirmed that 56 tweet IDs span partitions, including 22 shared by training and test. The sentiment tab currently loads these provisional models. A new group-aware split, training run and evaluation are required before reporting final sentiment results. The concrete form still needs checks for inputs beyond the training range and for implausible predictions.

## Environment

From the repository root, use Python 3.13 to create an isolated environment with `python -m venv .venv`. In PowerShell, install dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and check the installation with `.\.venv\Scripts\python.exe -m pip check`. On macOS or Linux use `.venv/bin/python` as the interpreter. The pinned environment was tested on Windows. Sentiment tokenization uses NLTK without downloading a corpus.

## Original data

Keep raw files unchanged. Git allows the small original concrete workbook and its source notes. Larger datasets and download archives are excluded. Recreate their paths on each machine.

| Source | Local input | Initial audit before cleaning |
| --- | --- | --- |
| [UCI Concrete](https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip) | Use datasets/concrete/Concrete_Data.xls or extract the original download there | 1,030 rows and 9 columns. Zero missing cells, 25 exact repeated rows, 1,005 retained. |
| [TensorFlow Flowers](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz) | Extract under datasets/ to obtain flower_photos/ | All 3,670 JPEGs decoded. Two same-class repeats and both files in one conflicting duplicate group were removed, leaving 3,666 images. The exact-match audit and limited near-copy screen do not rule out every visual near-duplicate. |
| [ArSAS](https://homepages.inf.ed.ac.uk/wmagdy/Resources/ArSAS.zip) | Extract to datasets/ArSAS/ArSAS..txt | 21,064 rows and 7 fields. The provisional token-based cleanup retained 20,264 records. The group-aware audit and corrected counts are pending. |

Concrete dataset attribution. I-Cheng Yeh (1998), Concrete Compressive Strength, UCI Machine Learning Repository. The source workbook is unchanged. [Dataset citation](https://doi.org/10.24432/C5PK67) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)

ArSAS has two dots in its original filename. Read as tab-separated UTF-8 with quotation marks treated literally. Use Tweet_text alone as input and Sentiment_label as target. Tweet IDs are for duplicate auditing and grouping. Raw counts were 7,840 Negative, 7,279 Neutral, 4,643 Positive and 1,302 Mixed.

## Train and evaluate

Run these commands from the repository root with the project environment active.

```powershell
python -m part_a_numerical.train
python -m part_b_images.train
python -m part_c_text.train
```

Each module records the split manifest, validation trials, selected settings, test metrics, and test predictions under `reports/concrete/`, `reports/flowers/`, or `reports/sentiment/`. The concrete report includes the training EDA and actual-versus-predicted plots. The classification reports include per-class metrics and confusion matrices.

The split uses seed 42. Repeated concrete predictor vectors stay together. Flowers are checked for decode failures and exact decoded duplicates. Current training code fits learned preprocessing on training rows and selects hyperparameters on validation rows. Running the current sentiment module still reproduces the overlapping row-based split, so defer the final sentiment training command until the group-aware correction is reviewed.

## Predict with saved models

Load trusted local artifacts with joblib from an environment that can import the project modules. Retrain when changing scikit-learn versions.

| Artifact prefix | Prediction input and output |
| --- | --- |
| `concrete_` | Pass a pandas DataFrame with the columns in `reports/concrete/results.json` under `feature_order`. Output is strength in MPa. |
| `flowers_` | Pass a sequence of RGB uint8 arrays. Use `decode_rgb` in `part_b_images.preprocessing` for uploaded bytes. The supervised pipelines output class names. For the K-Means bundle, call `pipeline.predict` and index `cluster_to_label` with the returned cluster IDs. |
| `sentiment_` | Pass a sequence of raw Unicode strings. The pipeline cleans, tokenizes and vectorizes each input before predicting the sentiment label. |

## Launch the GUI

Use Python 3.13 with the pinned dependencies. From the repository root in PowerShell, run `.\.venv\Scripts\python.exe -m streamlit run gui/app.py`. Open the address printed in the terminal. For each tab, choose a saved model and provide the input. Models become available after their training module produces the matching files in `models/`.

## Handoff

Read the [project report](reports/project_report.md) and complete the [submission worksheet](reports/submission_worksheet.md) with the team's real details and contribution history. The team leader submits the repository link and course-provided cover sheet. Keep the larger raw data archives out of Git and use the download links above to reproduce the inputs. The workbook and its source notes are eligible for inclusion with attribution.

This workspace is registered as a trusted Git directory for the current Windows user. If another account encounters a dubious ownership warning, use a checkout-specific exception for a repository you recognize.

```powershell
git -c "safe.directory=$((Get-Location).Path.Replace('\','/'))" status
```
