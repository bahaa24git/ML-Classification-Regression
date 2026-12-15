# Evaluation tables

These tables summarize the saved evaluation artifacts. The ArSAS tables document the provisional run with confirmed cross-split overlap. Replace that section after the group-aware evaluation.

## Concrete validation trials

Linear Regression used the default ordinary least-squares estimator with a fitted intercept and achieved a validation RMSE of 11.654 MPa. Both estimators used a training-fitted StandardScaler. KNN selection minimized validation RMSE.

| Neighbors | Weights | Validation RMSE (MPa) | Selected |
| --- | --- | --- | --- |
| 3 | uniform | 10.991 |  |
| 3 | distance | 9.791 |  |
| 5 | uniform | 10.255 |  |
| 5 | distance | 9.521 | Yes |
| 9 | uniform | 11.166 |  |
| 9 | distance | 9.874 |  |
| 15 | uniform | 11.132 |  |
| 15 | distance | 9.821 |  |
| 25 | uniform | 11.584 |  |
| 25 | distance | 10.248 |  |

## Flowers

### Original and resized dimensions

| Property | Value |
| --- | --- |
| Distinct original width-by-height pairs | 345 |
| Original width range in pixels | 143 to 1024 |
| Original height range in pixels | 159 to 442 |
| Resized RGB shape (height, width, channels) | 64 by 64 by 3 |
| Most common original sizes | 500 x 333 (635), 320 x 240 (618), 320 x 213 (331), 240 x 240 (208), 180 x 240 (155) |

The full original dimension distribution is in [flower results](flowers/results.json).

### Flower validation trials

All three methods were selected by validation macro F1. K-Means also tracked validation Silhouette.
PCA used 64 randomized components. Logistic Regression used an iteration limit of 1,000. K-Means used 10 initializations. Randomized components used seed 42.

| Model | Features | Input dimensions | Model dimensions | Tuned setting | Validation macro F1 | Validation Silhouette | Selected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | Color histograms | 48 | 48 | C = 0.1 | 0.3970 |  |  |
| Logistic Regression | Color histograms | 48 | 48 | C = 1.0 | 0.4099 |  |  |
| Logistic Regression | Color histograms | 48 | 48 | C = 10.0 | 0.4299 |  |  |
| KNN Classifier | Color histograms | 48 | 48 | n_neighbors = 3 | 0.3850 |  |  |
| KNN Classifier | Color histograms | 48 | 48 | n_neighbors = 5 | 0.3942 |  |  |
| KNN Classifier | Color histograms | 48 | 48 | n_neighbors = 11 | 0.4298 |  |  |
| K-Means | Color histograms | 48 | 48 | n_clusters = 5 | 0.2897 | 0.1419 |  |
| K-Means | Color histograms | 48 | 48 | n_clusters = 10 | 0.2962 | 0.1117 |  |
| K-Means | Color histograms | 48 | 48 | n_clusters = 15 | 0.3086 | 0.1039 |  |
| Logistic Regression | HOG plus color | 1812 | 1812 | C = 0.1 | 0.3056 |  |  |
| Logistic Regression | HOG plus color | 1812 | 1812 | C = 1.0 | 0.4235 |  |  |
| Logistic Regression | HOG plus color | 1812 | 1812 | C = 10.0 | 0.4522 |  |  |
| KNN Classifier | HOG plus color | 1812 | 1812 | n_neighbors = 3 | 0.3338 |  |  |
| KNN Classifier | HOG plus color | 1812 | 1812 | n_neighbors = 5 | 0.2839 |  |  |
| KNN Classifier | HOG plus color | 1812 | 1812 | n_neighbors = 11 | 0.2584 |  |  |
| K-Means | HOG plus color | 1812 | 1812 | n_clusters = 5 | 0.2357 | 0.0136 |  |
| K-Means | HOG plus color | 1812 | 1812 | n_clusters = 10 | 0.2373 | -0.0128 |  |
| K-Means | HOG plus color | 1812 | 1812 | n_clusters = 15 | 0.2563 | -0.0154 |  |
| Logistic Regression | Pixels with PCA | 12288 | 64 | C = 0.1 | 0.4982 |  | Yes |
| Logistic Regression | Pixels with PCA | 12288 | 64 | C = 1.0 | 0.4982 |  |  |
| Logistic Regression | Pixels with PCA | 12288 | 64 | C = 10.0 | 0.4982 |  |  |
| KNN Classifier | Pixels with PCA | 12288 | 64 | n_neighbors = 3 | 0.3949 |  |  |
| KNN Classifier | Pixels with PCA | 12288 | 64 | n_neighbors = 5 | 0.3976 |  |  |
| KNN Classifier | Pixels with PCA | 12288 | 64 | n_neighbors = 11 | 0.4351 |  | Yes |
| K-Means | Pixels with PCA | 12288 | 64 | n_clusters = 5 | 0.2071 | 0.1213 |  |
| K-Means | Pixels with PCA | 12288 | 64 | n_clusters = 10 | 0.2922 | 0.0873 |  |
| K-Means | Pixels with PCA | 12288 | 64 | n_clusters = 15 | 0.3288 | 0.0648 | Yes |

### Flower test metrics by class

| Model | Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | daisy | 0.3871 | 0.3789 | 0.3830 | 95 |
| Logistic Regression | dandelion | 0.4324 | 0.4741 | 0.4523 | 135 |
| Logistic Regression | roses | 0.5250 | 0.4375 | 0.4773 | 96 |
| Logistic Regression | sunflowers | 0.5225 | 0.5524 | 0.5370 | 105 |
| Logistic Regression | tulips | 0.3898 | 0.3866 | 0.3882 | 119 |
| KNN Classifier | daisy | 0.3333 | 0.1368 | 0.1940 | 95 |
| KNN Classifier | dandelion | 0.4049 | 0.7407 | 0.5236 | 135 |
| KNN Classifier | roses | 0.3953 | 0.1771 | 0.2446 | 96 |
| KNN Classifier | sunflowers | 0.5750 | 0.6571 | 0.6133 | 105 |
| KNN Classifier | tulips | 0.4554 | 0.3866 | 0.4182 | 119 |
| K-Means | daisy | 0.3478 | 0.2526 | 0.2927 | 95 |
| K-Means | dandelion | 0.3019 | 0.3556 | 0.3265 | 135 |
| K-Means | roses | 0.2778 | 0.0521 | 0.0877 | 96 |
| K-Means | sunflowers | 0.4528 | 0.4571 | 0.4550 | 105 |
| K-Means | tulips | 0.3232 | 0.5378 | 0.4038 | 119 |

### Training-derived K-Means label mapping

Test Silhouette was **0.06078** in the selected PCA feature space.

| Cluster | Predicted class | Training members |
| --- | --- | --- |
| 0 | sunflowers | 146 |
| 1 | dandelion | 154 |
| 2 | tulips | 263 |
| 3 | tulips | 281 |
| 4 | dandelion | 198 |
| 5 | daisy | 145 |
| 6 | roses | 102 |
| 7 | sunflowers | 225 |
| 8 | dandelion | 133 |
| 9 | tulips | 89 |
| 10 | sunflowers | 165 |
| 11 | daisy | 154 |
| 12 | tulips | 126 |
| 13 | tulips | 135 |
| 14 | dandelion | 250 |

## Arabic sentiment, provisional run

The duplicate-aware split and final test metrics are pending. The following values document the superseded row-based split. They are unsuitable as final accuracy estimates.

### Provisional validation trials

The vocabulary used a minimum document frequency of 2. Logistic Regression used an iteration limit of 1,500 and Linear SVM used an iteration limit of 10,000.

| Model | Vocabulary cap | Actual dimensions | N-grams | C | Class weights | Validation macro F1 | Selected in old run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 5000 | 5000 | 1 | 0.1 | Default | 0.5056 |  |
| Linear SVM | 5000 | 5000 | 1 | 0.1 | Default | 0.5402 |  |
| Logistic Regression | 5000 | 5000 | 1 | 0.1 | balanced | 0.5586 |  |
| Linear SVM | 5000 | 5000 | 1 | 0.1 | balanced | 0.5769 |  |
| Logistic Regression | 5000 | 5000 | 1 | 1.0 | Default | 0.5462 |  |
| Linear SVM | 5000 | 5000 | 1 | 1.0 | Default | 0.5515 |  |
| Logistic Regression | 5000 | 5000 | 1 | 1.0 | balanced | 0.5916 |  |
| Linear SVM | 5000 | 5000 | 1 | 1.0 | balanced | 0.5754 |  |
| Logistic Regression | 5000 | 5000 | 1 | 10.0 | Default | 0.5627 |  |
| Linear SVM | 5000 | 5000 | 1 | 10.0 | Default | 0.5422 |  |
| Logistic Regression | 5000 | 5000 | 1 | 10.0 | balanced | 0.5715 |  |
| Linear SVM | 5000 | 5000 | 1 | 10.0 | balanced | 0.5416 |  |
| Logistic Regression | 5000 | 5000 | 1 and 2 | 0.1 | Default | 0.5060 |  |
| Linear SVM | 5000 | 5000 | 1 and 2 | 0.1 | Default | 0.5351 |  |
| Logistic Regression | 5000 | 5000 | 1 and 2 | 0.1 | balanced | 0.5552 |  |
| Linear SVM | 5000 | 5000 | 1 and 2 | 0.1 | balanced | 0.5797 |  |
| Logistic Regression | 5000 | 5000 | 1 and 2 | 1.0 | Default | 0.5426 |  |
| Linear SVM | 5000 | 5000 | 1 and 2 | 1.0 | Default | 0.5563 |  |
| Logistic Regression | 5000 | 5000 | 1 and 2 | 1.0 | balanced | 0.5867 |  |
| Linear SVM | 5000 | 5000 | 1 and 2 | 1.0 | balanced | 0.5763 |  |
| Logistic Regression | 5000 | 5000 | 1 and 2 | 10.0 | Default | 0.5673 |  |
| Linear SVM | 5000 | 5000 | 1 and 2 | 10.0 | Default | 0.5408 |  |
| Logistic Regression | 5000 | 5000 | 1 and 2 | 10.0 | balanced | 0.5690 |  |
| Linear SVM | 5000 | 5000 | 1 and 2 | 10.0 | balanced | 0.5487 |  |
| Logistic Regression | 15000 | 15000 | 1 | 0.1 | Default | 0.4998 |  |
| Linear SVM | 15000 | 15000 | 1 | 0.1 | Default | 0.5425 |  |
| Logistic Regression | 15000 | 15000 | 1 | 0.1 | balanced | 0.5622 |  |
| Linear SVM | 15000 | 15000 | 1 | 0.1 | balanced | 0.5751 |  |
| Logistic Regression | 15000 | 15000 | 1 | 1.0 | Default | 0.5469 |  |
| Linear SVM | 15000 | 15000 | 1 | 1.0 | Default | 0.5572 |  |
| Logistic Regression | 15000 | 15000 | 1 | 1.0 | balanced | 0.5916 |  |
| Linear SVM | 15000 | 15000 | 1 | 1.0 | balanced | 0.5771 |  |
| Logistic Regression | 15000 | 15000 | 1 | 10.0 | Default | 0.5708 |  |
| Linear SVM | 15000 | 15000 | 1 | 10.0 | Default | 0.5460 |  |
| Logistic Regression | 15000 | 15000 | 1 | 10.0 | balanced | 0.5782 |  |
| Linear SVM | 15000 | 15000 | 1 | 10.0 | balanced | 0.5467 |  |
| Logistic Regression | 15000 | 15000 | 1 and 2 | 0.1 | Default | 0.4997 |  |
| Linear SVM | 15000 | 15000 | 1 and 2 | 0.1 | Default | 0.5347 |  |
| Logistic Regression | 15000 | 15000 | 1 and 2 | 0.1 | balanced | 0.5525 |  |
| Linear SVM | 15000 | 15000 | 1 and 2 | 0.1 | balanced | 0.5851 | Yes |
| Logistic Regression | 15000 | 15000 | 1 and 2 | 1.0 | Default | 0.5460 |  |
| Linear SVM | 15000 | 15000 | 1 and 2 | 1.0 | Default | 0.5530 |  |
| Logistic Regression | 15000 | 15000 | 1 and 2 | 1.0 | balanced | 0.5925 | Yes |
| Linear SVM | 15000 | 15000 | 1 and 2 | 1.0 | balanced | 0.5713 |  |
| Logistic Regression | 15000 | 15000 | 1 and 2 | 10.0 | Default | 0.5616 |  |
| Linear SVM | 15000 | 15000 | 1 and 2 | 10.0 | Default | 0.5448 |  |
| Logistic Regression | 15000 | 15000 | 1 and 2 | 10.0 | balanced | 0.5743 |  |
| Linear SVM | 15000 | 15000 | 1 and 2 | 10.0 | balanced | 0.5466 |  |

### Provisional test metrics by class

| Model | Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | Negative | 0.7658 | 0.7316 | 0.7483 | 1140 |
| Logistic Regression | Neutral | 0.7732 | 0.7709 | 0.7720 | 1039 |
| Logistic Regression | Positive | 0.6715 | 0.6217 | 0.6456 | 674 |
| Logistic Regression | Mixed | 0.2027 | 0.3155 | 0.2469 | 187 |
| Linear SVM | Negative | 0.7397 | 0.8351 | 0.7845 | 1140 |
| Linear SVM | Neutral | 0.7590 | 0.7883 | 0.7734 | 1039 |
| Linear SVM | Positive | 0.6927 | 0.5920 | 0.6384 | 674 |
| Linear SVM | Mixed | 0.2653 | 0.1390 | 0.1825 | 187 |
