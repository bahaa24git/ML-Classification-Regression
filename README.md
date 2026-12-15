# Machine Learning Project: Regression and Classification

A machine learning course project with three parts and a GUI:

| Part | Data | Task | Models |
|---|---|---|---|
| A | Concrete Compressive Strength (numbers) | Regression | Linear Regression, KNN Regressor |
| B | Flower photos, 5 classes (images) | Classification | Logistic Regression, KNN, K-Means |
| C | ArSAS Arabic tweets, 4 sentiments (text) | Classification | Logistic Regression, Linear SVM |
| D | GUI | Uses the saved models (no retraining) | |

Each part is a Jupyter notebook that shows the whole process: loading, cleaning, EDA, preprocessing, tuning on a validation set, the final test evaluation and a discussion.

## Project structure

```
datasets/                  the original datasets (only the concrete file is in Git, see below)
part_a_numerical/          part_a_regression.ipynb
part_b_images/             part_b_image_classification.ipynb
part_c_text/               part_c_text_classification.ipynb
models/                    saved models (.joblib), created by the notebooks
reports/                   charts, results.json and test_set.csv for each part, GUI screenshots
gui/app.py                 Streamlit GUI
requirements.txt
```

## Setup

Python 3.13. From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Datasets

The flower photos and the Arabic tweets are too large for Git. Download them and extract them into `datasets/`:

| Dataset | Download | Put it here |
|---|---|---|
| Concrete Compressive Strength (I-Cheng Yeh, 1998, UCI) | already included | `datasets/concrete/Concrete_Data.xls` |
| TensorFlow Flowers | [flower_photos.tgz](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz) | `datasets/flower_photos/<class>/*.jpg` |
| ArSAS (Elmadany, Mubarak & Magdy, 2018) | [ArSAS.zip](https://homepages.inf.ed.ac.uk/wmagdy/Resources/ArSAS.zip) | `datasets/ArSAS/ArSAS..txt` (two dots in the original name) |

Concrete dataset: [citation](https://doi.org/10.24432/C5PK67), [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).

## Run the notebooks

Open the notebooks in Jupyter or VS Code and run all cells, or run them from the terminal:

```powershell
jupyter nbconvert --to notebook --execute --inplace part_a_numerical/part_a_regression.ipynb
jupyter nbconvert --to notebook --execute --inplace part_b_images/part_b_image_classification.ipynb
jupyter nbconvert --to notebook --execute --inplace part_c_text/part_c_text_classification.ipynb
```

Each notebook saves its models to `models/` and its charts, `results.json` and `test_set.csv` to `reports/<part>/`.

Common rules in all parts:
* 70 / 15 / 15 train / validation / test split with `random_state = 42` (stratified for classification).
* Scalers, PCA and TF-IDF are fitted on the training set only.
* Hyperparameters are chosen on the validation set. The test set is used once, at the end.
* Duplicates are removed before splitting, so the same sample cannot be in both training and test.

## Results (test set)

**Part A: concrete strength** (1,005 rows after removing 25 duplicates)

| Model | MAE (MPa) | RMSE (MPa) | R² |
|---|---:|---:|---:|
| Linear Regression | 7.82 | 9.39 | 0.627 |
| KNN Regressor (k = 5, distance) | **6.20** | **8.41** | **0.701** |

**Part B: flowers** (3,666 images, 5 classes, resized to 64×64)

| Model | Features | Accuracy | Macro F1 |
|---|---|---:|---:|
| Logistic Regression (C = 0.003) | HOG + HSV colour | **0.580** | **0.575** |
| KNN (k = 15) | HSV colour | 0.498 | 0.484 |
| K-Means (10 clusters → labels) | colour + PCA(10) | 0.349 | 0.323 |

K-Means Silhouette score on the test set: 0.136.

**Part C: Arabic sentiment** (20,057 tweets after removing duplicates and conflicting labels)

| Model | TF-IDF vocabulary | Accuracy | Macro F1 |
|---|---|---:|---:|
| Logistic Regression (C = 1, balanced) | 10,000 words | 0.702 | **0.606** |
| Linear SVM (C = 0.3, balanced) | 20,000 words + word pairs | **0.732** | 0.602 |

## GUI

Run the notebooks first (or use the models already in `models/`), then from the project folder:

```powershell
streamlit run gui/app.py
```

The GUI opens in the browser at http://localhost:8501. It has one tab per part. In each tab you can:
* pick an example from the **test set** (filter by class or press **Random**) and compare the predictions with the true answer, or
* enter your own input: concrete mix values (sliders or exact numbers), your own flower photo, or your own Arabic text.

The predictions of all the models are shown side by side, with class probabilities for the classifiers. The GUI only loads the saved models. It never retrains them.

Picking flower photos from the test set needs `datasets/flower_photos/`. The concrete and tweet examples come from `reports/*/test_set.csv`.

| Concrete | Flowers | Sentiment |
|---|---|---|
| ![Concrete tab](reports/screenshots/concrete.png) | ![Flower tab](reports/screenshots/flowers.png) | ![Sentiment tab](reports/screenshots/sentiment.png) |
