# Machine Learning Project Report

This report covers the three parts of the project:

* **Part A:** regression on numerical data.
* **Part B:** classification of images.
* **Part C:** classification of text.

The full process and every chart are in the notebooks:

* `part_a_numerical/part_a_regression.ipynb`
* `part_b_images/part_b_image_classification.ipynb`
* `part_c_text/part_c_text_classification.ipynb`

**Rules used in every part**

* The data is split 70% train, 15% validation and 15% test, with `random_state = 42`. The split is stratified for classification.
* Scalers, PCA and TF-IDF are fitted on the training set only.
* Hyperparameters are chosen on the validation set.
* The test set is used once, at the end.
* Duplicates are removed before the split, so the same sample cannot appear in both training and test.

---

## Part A: Concrete Compressive Strength (Regression)

### 1. Dataset

| Item | Value |
|---|---|
| Name | Concrete Compressive Strength (I-Cheng Yeh, 1998) |
| Source | https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength |
| Samples | 1,030 rows. 25 exact duplicate rows were removed, leaving 1,005 |
| Inputs | 8 numeric features: cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate and fine aggregate (all in kg/m³), and age in days |
| Target | Compressive strength (MPa) |
| Train / validation / test | 703 / 150 / 152 |

Some rows have the same 8 inputs but a different measured strength (repeated lab tests). The split keeps all the rows that share the same inputs in the same set. Otherwise KNN could "remember" a test answer from its twin in the training set.

### 2. Preprocessing and features

* **Missing values:** checked; there are none.
* **Duplicates:** 25 removed.
* **Categorical columns:** none, so no encoding is needed.
* **Outliers:** detected with boxplots and the IQR rule, then kept. They are real measurements, mostly old concrete aged 90–365 days.
* **Scaling:** `StandardScaler`, fitted on the training set inside a Pipeline. KNN needs it because it uses distances.
* **EDA, on the training set only:** summary statistics, histograms, correlation heatmap, scatter plots and boxplots.
* **Features:** the 8 original numeric features, so the final dimension is **8**.

### 3. Models and hyperparameters

| Model | Hyperparameters tried | How they were chosen | Final values |
|---|---|---|---|
| Linear Regression | none to tune | – | default (ordinary least squares) |
| KNN Regressor | `n_neighbors` = 1 … 30, `weights` = uniform / distance (60 combinations) | lowest validation RMSE | **k = 5, weights = distance** (validation RMSE 9.52) |

Validation scores:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 9.33 | 11.65 | 0.488 |
| KNN Regressor | 7.13 | 9.52 | 0.658 |

### 4. Results on the test set

| Model | MAE (MPa) | RMSE (MPa) | R² |
|---|---:|---:|---:|
| Linear Regression | 7.82 | 9.39 | 0.627 |
| **KNN Regressor** | **6.20** | **8.41** | **0.701** |

Predicted vs Actual for both models:

![Predicted vs Actual](concrete/predicted_vs_actual.png)

### 5. Comparison and discussion

**KNN is better on all three metrics.**

* Linear Regression can only fit a straight line. Strength is not linear: it rises fast in the first 28 days and then flattens, and the effect of water depends on the amount of cement. So Linear Regression underfits.
* KNN makes no assumption about the shape of the relationship. It predicts from the most similar mixes in the training set.

**Where the models make mistakes.** Test MAE (MPa) by age group:

| Age (days) | Linear Regression | KNN | Test samples |
|---|---:|---:|---:|
| 1–7 | 10.55 | 8.03 | 39 |
| 8–28 | 5.89 | 5.76 | 79 |
| 29–90 | 9.22 | 7.16 | 14 |
| 91–365 | 9.19 | 3.74 | 20 |

* Both models are worst on very young concrete (1–7 days), where strength changes quickly from day to day.
* Linear Regression over-predicts weak concrete and under-predicts very strong concrete (above 60 MPa).
* For old concrete, KNN's error is less than half of Linear Regression's.
* RMSE is higher than MAE for both models, which means there are a few large errors.

---

## Part B: Flower Images (Classification)

### 1. Dataset

| Item | Value |
|---|---|
| Name | TensorFlow Flowers (`flower_photos`), the same photos as Kaggle "Flowers Recognition" |
| Source | https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz |
| Samples | 3,670 JPEG files. All could be read. 4 exact duplicates were removed (see below), leaving **3,666** |
| Classes | 5: daisy, dandelion, roses, sunflowers, tulips |
| Original image size | Varies. Width 143–1024 px and height 159–442 px. The most common sizes are 500×333 and 320×240 |
| Size after resizing | **64 × 64** pixels, RGB |

The 4 duplicates removed were:
* 2 same-class duplicates (sunflowers), keeping one copy of each image.
* Both copies of one image that appeared in both roses and tulips, because its label is ambiguous.

Samples per class and split:

| Class | Total | Train | Validation | Test |
|---|---:|---:|---:|---:|
| daisy | 633 | 443 | 95 | 95 |
| dandelion | 898 | 628 | 135 | 135 |
| roses | 640 | 448 | 96 | 96 |
| sunflowers | 697 | 488 | 104 | 105 |
| tulips | 798 | 559 | 120 | 119 |
| **Total** | **3,666** | **2,566** | **550** | **550** |

### 2. Preprocessing and features

* Decode each image as RGB.
* Resize to 64×64 (`cv2.INTER_AREA`).
* Normalise pixel values to [0, 1].

Three feature types were compared:

| Name | Features | Dimension |
|---|---|---:|
| `pixels` + PCA | flattened normalised pixels (64·64·3 = 12,288), reduced with PCA | 100 |
| `color` | HSV colour histograms (36 hue + 16 saturation + 16 value bins) of the whole image and of the centre crop | 136 |
| `hog_color` | **HOG** (9 orientations, 16×16-pixel cells, 2×2 blocks = 324) + the colour features (136) | **460** |

`StandardScaler` (for `color` and `hog_color`) and `PCA` (for `pixels`) are fitted on the training images only.

Final feature dimensions:
* **Logistic Regression:** 460 (HOG + colour).
* **KNN:** 136 (colour).
* **K-Means:** 10 (colour, scaled, then PCA to 10 dimensions).

### 3. Models and hyperparameters

| Model | Hyperparameters tried | How they were chosen | Final values |
|---|---|---|---|
| Logistic Regression | `C` ∈ {0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1, 10} × 3 feature types | highest validation accuracy (then macro F1) | **C = 0.003, HOG + colour** (validation accuracy 0.596) |
| KNN | `k` ∈ {1, 3, 5, 7, 11, 15, 21, 31} × `weights` ∈ {uniform, distance} × 3 feature types | highest validation accuracy (then macro F1) | **k = 15, uniform, colour** (validation accuracy 0.536) |
| K-Means | `n_clusters` ∈ {5, 8, 10, 15, 20} | highest validation accuracy after the cluster → label mapping | **n_clusters = 10** (validation accuracy 0.380) |

K-Means validation results:

| n_clusters | Validation accuracy | Validation macro F1 | Validation Silhouette |
|---:|---:|---:|---:|
| 5 | 0.316 | 0.211 | 0.127 |
| 8 | 0.344 | 0.273 | 0.151 |
| **10** | **0.380** | 0.363 | 0.155 |
| 15 | 0.358 | 0.306 | 0.137 |
| 20 | 0.378 | 0.365 | 0.118 |

### 4. Results on the test set

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| **Logistic Regression** | **0.580** | **0.584** | **0.573** | **0.575** |
| KNN | 0.498 | 0.500 | 0.491 | 0.484 |
| K-Means (mapped) | 0.349 | 0.379 | 0.340 | 0.323 |

**Precision / recall / F1 per class**

| Class | LR precision | LR recall | LR F1 | KNN precision | KNN recall | KNN F1 | K-Means precision | K-Means recall | K-Means F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| daisy | 0.522 | 0.495 | 0.508 | 0.396 | 0.379 | 0.387 | 0.304 | 0.358 | 0.329 |
| dandelion | 0.552 | 0.630 | 0.588 | 0.575 | 0.511 | 0.541 | 0.316 | 0.630 | 0.421 |
| roses | 0.643 | 0.469 | 0.542 | 0.547 | 0.302 | 0.389 | 0.397 | 0.323 | 0.356 |
| sunflowers | 0.607 | 0.676 | 0.640 | 0.542 | 0.733 | 0.623 | 0.485 | 0.314 | 0.382 |
| tulips | 0.597 | 0.597 | 0.597 | 0.438 | 0.529 | 0.479 | 0.391 | 0.076 | 0.127 |

**Confusion matrices** (rows = true class, columns = predicted class):

Logistic Regression

| true \ predicted | daisy | dandelion | roses | sunflowers | tulips |
|---|---:|---:|---:|---:|---:|
| daisy | **47** | 27 | 5 | 9 | 7 |
| dandelion | 21 | **85** | 3 | 17 | 9 |
| roses | 8 | 18 | **45** | 5 | 20 |
| sunflowers | 7 | 12 | 3 | **71** | 12 |
| tulips | 7 | 12 | 14 | 15 | **71** |

KNN

| true \ predicted | daisy | dandelion | roses | sunflowers | tulips |
|---|---:|---:|---:|---:|---:|
| daisy | **36** | 25 | 4 | 13 | 17 |
| dandelion | 28 | **69** | 1 | 22 | 15 |
| roses | 13 | 13 | **29** | 10 | 31 |
| sunflowers | 5 | 3 | 2 | **77** | 18 |
| tulips | 9 | 10 | 17 | 20 | **63** |

K-Means (after mapping clusters to labels)

| true \ predicted | daisy | dandelion | roses | sunflowers | tulips |
|---|---:|---:|---:|---:|---:|
| daisy | **34** | 52 | 3 | 4 | 2 |
| dandelion | 26 | **85** | 6 | 15 | 3 |
| roses | 22 | 31 | **31** | 3 | 9 |
| sunflowers | 13 | 43 | 16 | **33** | 0 |
| tulips | 17 | 58 | 22 | 13 | **9** |

![Confusion matrices](flowers/confusion_matrices.png)

**K-Means cluster → label mapping.** Each cluster is mapped to the most common true label among the training images in it. Purity is the share of that label in the cluster.

| Cluster | daisy | dandelion | roses | sunflowers | tulips | Mapped to | Purity |
|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 75 | 114 | 21 | 81 | 66 | dandelion | 0.32 |
| 1 | 22 | 18 | 12 | 6 | 15 | daisy | 0.30 |
| 2 | 22 | 34 | 29 | 3 | 20 | dandelion | 0.31 |
| 3 | 54 | 118 | 59 | 69 | 96 | dandelion | 0.30 |
| 4 | 3 | 5 | 38 | 2 | 49 | tulips | 0.51 |
| 5 | 47 | 104 | 45 | 204 | 77 | sunflowers | 0.43 |
| 6 | 21 | 32 | 24 | 13 | 17 | dandelion | 0.30 |
| 7 | 44 | 54 | 22 | 16 | 44 | dandelion | 0.30 |
| 8 | 17 | 41 | 142 | 50 | 119 | roses | 0.38 |
| 9 | 138 | 108 | 56 | 44 | 56 | daisy | 0.34 |

**Silhouette score (test set): 0.136.** The clusters are weakly separated but the score is positive.

### 5. Comparison and discussion

**Logistic Regression is the best model:** 58% accuracy, compared with 50% for KNN and 35% for K-Means. Random guessing gives about 20%.

* **Logistic Regression** learns a weight for every feature. It finds which colours and edge directions matter for each class and ignores the rest. The small C (strong regularisation) stops it from overfitting the 460 features.
* **KNN** gives every feature the same importance in its distance, so background pixels (grass, sky, leaves) count as much as the flower. That is why it worked best with the smaller colour-only features.
* **K-Means** never sees the labels. It groups images by visual similarity (often the background colour or brightness), not by species. The purity of every cluster is low (0.30–0.51), and 5 of the 10 clusters map to dandelion, the largest class. As a result, almost no test image is predicted as tulips (recall 0.08).

**Where the models make mistakes:**

* **Daisy ↔ dandelion** is the most common confusion: 27 daisies predicted as dandelion and 21 the other way, for Logistic Regression. Both flowers have a round centre and thin petals, and a white dandelion seed head looks like a daisy.
* **Roses → tulips:** 20 for Logistic Regression and 31 for KNN. Both are red/pink with similar petals, so colour alone cannot separate them.
* **Dandelion → sunflowers:** both are yellow with a radial shape.
* Hard images include small flowers in a large background, unusual lighting, and photos that contain several kinds of flower.

---

## Part C: Arabic Tweet Sentiment (Text Classification)

### 1. Dataset

| Item | Value |
|---|---|
| Name | ArSAS: Arabic Speech-Act and Sentiment corpus of tweets (Elmadany, Mubarak & Magdy, 2018) |
| Source | https://homepages.inf.ed.ac.uk/wmagdy/Resources/ArSAS.zip |
| Samples | 21,064 tweets. After removing duplicates and conflicting labels: **20,057** |
| Input / target | `Tweet_text` / `Sentiment_label` |
| Classes | 4: Negative, Neutral, Positive, Mixed |

Samples per class and split:

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Negative | 5,243 | 1,124 | 1,124 | 7,491 |
| Neutral | 4,822 | 1,034 | 1,033 | 6,889 |
| Positive | 3,121 | 669 | 669 | 4,459 |
| Mixed | 853 | 182 | 183 | 1,218 |
| **Total** | **14,039** | **3,009** | **3,009** | **20,057** |

The classes are imbalanced: Mixed is only about 6% of the tweets.

### 2. Preprocessing and features

**Removing duplicates.** This prevents leakage between the splits. After the split, a check confirms that no tweet ID and no cleaned text appears in two sets.

* Tweet IDs with conflicting labels: 152 rows removed.
* Duplicate tweet IDs with the same label: 284 removed.
* Identical cleaned texts with conflicting labels: 240 removed.
* Identical cleaned texts with the same label: 331 removed.

**Text cleaning:**

* Decode HTML entities and remove HTML tags.
* Remove URLs and @mentions.
* Apply Unicode NFKC normalisation and lowercase the text.
* Normalise Alef variants (أ إ آ ٱ → ا).
* Remove tatweel (ـ) and diacritics.
* Remove punctuation and numbers.
* Keep emoji, which carry sentiment.
* Remove 24 Arabic stopwords. Negations (لا، لم، لن، ما) are kept.
* Tokenise with NLTK `WordPunctTokenizer`.

**Features: TF-IDF**, fitted on the training tweets only, with `min_df = 2` and `sublinear_tf = True`.

* The training tweets contain 47,688 distinct tokens. With `min_df = 2`, 17,934 unigrams are left.
* The vocabulary size (`max_features`) and n-grams were tuned. The final vocabulary sizes are:
  * **Logistic Regression: 10,000** unigrams.
  * **Linear SVM: 20,000** unigrams + bigrams.

### 3. Models and hyperparameters

All combinations were tried, 120 models in total. The selection criterion is **validation macro F1**, because the classes are imbalanced.

| Model | Hyperparameters tried | Final values |
|---|---|---|
| Logistic Regression | `C` ∈ {0.1, 0.3, 1, 3, 10}, `class_weight` ∈ {None, balanced}, `max_features` ∈ {5,000, 10,000, 20,000}, `ngram_range` ∈ {(1,1), (1,2)} | **C = 1, balanced, 10,000 features, unigrams** (validation macro F1 0.598) |
| Linear SVM | `C` ∈ {0.01, 0.03, 0.1, 0.3, 1}, plus the same `class_weight`, `max_features` and `ngram_range` options | **C = 0.3, balanced, 20,000 features, unigrams + bigrams** (validation macro F1 0.594) |

### 4. Results on the test set

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.702 | 0.607 | **0.612** | **0.606** |
| Linear SVM | **0.732** | **0.609** | 0.599 | 0.602 |

**Precision / recall / F1 per class**

| Class | LR precision | LR recall | LR F1 | SVM precision | SVM recall | SVM F1 |
|---|---:|---:|---:|---:|---:|---:|
| Negative | 0.752 | 0.729 | 0.740 | 0.751 | 0.811 | 0.780 |
| Neutral | 0.816 | 0.783 | 0.799 | 0.792 | 0.807 | 0.800 |
| Positive | 0.679 | 0.646 | 0.662 | 0.704 | 0.647 | 0.674 |
| Mixed | 0.181 | 0.290 | 0.223 | 0.189 | 0.131 | 0.155 |

**Confusion matrices** (rows = true class, columns = predicted class):

Logistic Regression

| true \ predicted | Negative | Neutral | Positive | Mixed |
|---|---:|---:|---:|---:|
| Negative | **819** | 79 | 76 | 150 |
| Neutral | 91 | **809** | 94 | 39 |
| Positive | 92 | 94 | **432** | 51 |
| Mixed | 87 | 9 | 34 | **53** |

Linear SVM

| true \ predicted | Negative | Neutral | Positive | Mixed |
|---|---:|---:|---:|---:|
| Negative | **912** | 93 | 66 | 53 |
| Neutral | 99 | **834** | 77 | 23 |
| Positive | 98 | 111 | **433** | 27 |
| Mixed | 105 | 15 | 39 | **24** |

![Confusion matrices](sentiment/confusion_matrices.png)

### 5. Comparison and discussion

The two models are very close, and which one is better depends on the metric:

* **Linear SVM has higher accuracy** (73.2% vs 70.2%). It is better on the large classes, for example Negative recall 0.81 vs 0.73. Linear SVMs work well on high-dimensional, sparse TF-IDF vectors.
* **Logistic Regression has slightly higher macro F1** and finds more than twice as many Mixed tweets (recall 0.29 vs 0.13). The price is more false Mixed predictions: 150 Negative tweets were predicted as Mixed.
* Both are linear models on TF-IDF features, so they learn similar rules, which is why their scores are close. Choose the SVM if overall accuracy matters most, and Logistic Regression if every class matters equally.

**Where the models make mistakes:**

* **Mixed is the hardest class** (F1 0.16–0.22).
  * It is the smallest class.
  * A Mixed tweet contains both positive and negative words, and a bag-of-words model cannot tell how the parts of the sentence relate.
  * Its top words are contrast words such as لكن، رغم، لو (but, although, if).
* **Positive ↔ Neutral and Positive/Neutral → Negative.** Many tweets are news about football or politics. The same topic words (صلاح، مصر، تصفيات) appear in all classes, and the sentiment is often subtle or sarcastic.
* **Negation and sarcasm.** TF-IDF loses word order, so "مش حلو" (not nice) can look positive. Bigrams help a little.
* The most important words per class make sense:
  * **Positive:** مبروك، شكرا، بالتوفيق، فخر، ❤، 💪.
  * **Negative:** يلعن، قتل، فشنك.
  * **Neutral:** news words such as عاجل، مباشر، اخبار.

---

## GUI

The GUI is a Streamlit app (`gui/app.py`). Start it with `streamlit run gui/app.py`.

* It loads the saved models from `models/` and never retrains them.
* Each tab can take an example from the test set, with its true answer shown, or the user's own input.
* The predictions of all the models are shown side by side.

**Concrete strength:** the user enters a mix (sliders or exact numbers) and gets the strength predicted by both models.

![Concrete tab](screenshots/concrete.png)

**Flower classification:** a test photo or an uploaded photo. The tab shows the predictions of the three models and the class probabilities.

![Flower tab](screenshots/flowers.png)

**Arabic sentiment:** a test tweet or the user's own text. The tab shows the text after cleaning and the predictions of both models.

![Sentiment tab](screenshots/sentiment.png)

---

## Contribution table

| Team member | Student ID | Contribution |
|---|---|---|
| Ahmed Abdelmoaty| 212231115 | everything |

