# Numerical, image, and Arabic text models

All learned preprocessing and model fitting used training data only. Validation chose settings using RMSE for KNN regression and macro F1 for classification. The selected settings were fixed before the held-out test evaluation. Splits are recorded as CSV files with seed 42.

The ArSAS split, scores, and demo are provisional. An independent audit confirmed 56 tweet IDs across partitions, including 22 shared by training and test. The current numbers document the audited run and must be replaced after group-aware splitting and final verification.

The [evaluation tables](evaluation_tables.md) list the validation trials, original flower dimensions, per-class metrics, and K-Means cluster mapping.

## Concrete strength

The original UCI workbook contains 1,030 measurements, eight numeric inputs and a continuous strength target in MPa. Cement, slag, fly ash, water, superplasticizer, coarse aggregate and fine aggregate are measured in kg/m³. Age is measured in days. The workbook had zero missing cells, so it needed no imputation. All inputs are numeric.

After removing 25 identical rows, 1,005 records remained. Identical predictor vectors stayed together even when their measured strengths differed. The split contained 703 training, 150 validation and 152 test rows. The training IQR audit flagged age most often, with 44 values above 119 days or below the lower fence. A long curing age can be valid, so the audit kept these rows. The scaler was fitted only on the training split.

| Model | Validation RMSE (MPa) | Test MAE (MPa) | Test RMSE (MPa) | Test R² |
| --- | ---: | ---: | ---: | ---: |
| Linear regression | 11.65 | 7.82 | 9.39 | 0.627 |
| KNN regression | 9.52 | 6.20 | 8.41 | 0.701 |

Five neighbor counts and two weighting schemes were evaluated. Five neighbors with distance weighting gave the lowest validation RMSE. KNN may benefit from local relationships between mix composition, age and strength. Both models have RMSE above MAE, indicating that some large misses contribute disproportionately to squared error.

[Source workbook](https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip) · [Metrics and trials](concrete/results.json) · [Histograms](concrete/training_histograms.png) · [Correlations](concrete/training_correlations.png) · [Boxplots](concrete/training_boxplots.png) · [Linear actual vs predicted](concrete/linear_regression_actual_vs_predicted.png) · [KNN actual vs predicted](concrete/knn_regressor_actual_vs_predicted.png)

## Flower recognition

All 3,670 JPEGs decoded. The audit removed two same-class duplicates and both files in a duplicate group shared by roses and tulips. The 3,666 retained files were split into 2,566 training images, 550 validation images and 550 test images. The audit compared exact decoded pixels. Visually near-identical images may still be present across splits.

| Folder | Raw | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| Daisy | 633 | 443 | 95 | 95 |
| Dandelion | 898 | 628 | 135 | 135 |
| Roses | 641 | 448 | 96 | 96 |
| Sunflowers | 699 | 488 | 104 | 105 |
| Tulips | 799 | 559 | 120 | 119 |

Images were decoded to RGB, resized to 64 × 64, and divided by 255. The runs compared 48 color histogram values, 1,812 combined HOG and color features, and 12,288 flattened pixels projected into 64 PCA components. PCA used training images only. The evaluation appendix summarizes the original dimensions and records the feature settings for each trial.

| Model | Selected configuration | Test accuracy | Test macro F1 |
| --- | --- | ---: | ---: |
| Logistic regression | PCA pixels, C = 0.1 | 44.7% | 0.448 |
| KNN classification | PCA pixels, 11 neighbors | 44.5% | 0.399 |
| K-Means | PCA pixels, 15 clusters | 34.4% | 0.313 |

One of KNN's most frequent errors was calling daisies dandelions, which happened for 54 of 95 test daisies. Logistic regression made that error 33 times and achieved higher macro F1. K-Means used no labels to fit its centroids. Each centroid's training majority label was frozen and applied to unseen assignments. Its test Silhouette score of 0.061 indicates weak separation in the selected feature representation. Colors and backgrounds can be shared across species, so even a recognizable visual cluster can contain several species.

[Source archive](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz) · [Metrics, trials and cluster mapping](flowers/results.json) · [Logistic regression confusion matrix](flowers/logistic_regression_confusion.png) · [KNN confusion matrix](flowers/knn_classifier_confusion.png) · [K-Means confusion matrix](flowers/kmeans_confusion.png)

## Arabic sentiment, provisional run

ArSAS contains 21,064 Arabic tweets in four sentiment classes. After tokenization, 312 records shared a token sequence with a conflicting label and were removed. Another 488 same-label repeats were removed. No records had missing text or labels or became empty after cleaning. The 20,264 retained records were split into 14,184 training, 3,040 validation and 3,040 test examples.

| Sentiment | Raw | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| Negative | 7,840 | 5,321 | 1,140 | 1,140 |
| Neutral | 7,279 | 4,850 | 1,040 | 1,039 |
| Positive | 4,643 | 3,144 | 674 | 674 |
| Mixed | 1,302 | 869 | 186 | 187 |

The cleaner removed URLs, mentions, markup, digits, punctuation, diacritics and tatweel. It normalized Alef variants, lowercased Latin fragments, kept sentiment symbols such as emoji and used a small stopword list that preserves negators. TF-IDF fitted only on training examples. Its trials compared 5,000 and 15,000 vocabulary caps and unigram and bigram ranges. Both selected models used 15,000 features with unigrams and bigrams and balanced class weights.

| Model | Selected C | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: |
| Logistic regression | 1.0 | 69.5% | 0.603 |
| Linear SVM | 0.1 | 72.2% | 0.595 |

Linear SVM classified more negative tweets correctly and achieved higher overall accuracy. Logistic regression identified 59 of 187 Mixed examples versus 26 for SVM. SVM classified 112 of the 187 Mixed tweets as Negative. These errors show why both accuracy and per-class recall matter for this dataset.

[Author's original release](https://homepages.inf.ed.ac.uk/wmagdy/Resources/ArSAS.zip) · [Metrics and trials](sentiment/results.json) · [Logistic regression confusion matrix](sentiment/logistic_regression_confusion.png) · [SVM confusion matrix](sentiment/linear_svm_confusion.png)

## Interface and submission

The Streamlit app reads saved pipelines for concrete strength, flowers and Arabic sentiment. A browser test in a fresh Python 3.13 environment exercised all seven model choices and matched each result to a direct prediction from its saved artifact. It also checked an invalid water value, a corrupt image, blank sentiment input and right-to-left text. A separate test confirmed that absent model files disable prediction.

| Concrete strength | Flower classification | Arabic sentiment |
| --- | --- | --- |
| [23.86 MPa prediction](screenshots/concrete.png) | [Sunflower upload, preview and prediction](screenshots/flowers.png) | [Provisional demo with right-to-left input](screenshots/sentiment.png) |

Setup and execution are documented in the [README](../README.md).

## Team contributions

Pending the team's verified entries. Record actual work in the [submission worksheet](submission_worksheet.md) and transfer the completed contribution table here before finalizing the report.
