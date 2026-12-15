# Implementation and discussion roadmap

Use each checkpoint as a review before moving to the next. The candidate values below are starting points. Record real validation results before selecting anything.

## 1. Freeze the data splits

Study pandas grouping and scikit-learn model selection. Preserve raw IDs, count rejected records by reason and inspect conflicting labels. Remove confirmed accidental copies or keep related observations in the same partition. Document ambiguous cases. Verify at least 1,000 numerical records, 1,000 labeled texts and 100 images per class across 3–5 roughly balanced classes.

Reserve 30% and divide that portion equally for validation and testing. Stratify both classification splits and use random_state=42 wherever supported. When groups remain, use group-aware splitting and verify approximate proportions. Save IDs, split sizes and class counts. Assert zero overlap in IDs and duplicate groups. Restrict exploratory modeling decisions to training data. Fit every learned transformation on training alone. Use validation for all choices. Freeze all candidates before a single final test evaluation.

Discussion question — Why can stratification alone leave duplicates on both sides?

## 2. Concrete regression

Study pandas, xlrd, Matplotlib, StandardScaler and Pipeline. Check units against the original readme. Describe cement, slag, fly ash, water, superplasticizer, coarse aggregate and fine aggregate in kg/m³, age in days and strength in MPa. Verify numeric types. Numeric inputs need no categorical encoding and the observed complete table needs no imputation. Inspect the 25 repeats before removal. Removing only those would leave 1,005 rows.

Produce training summary statistics, histograms, a labeled correlation heatmap and boxplots. Check extremes against plausible units and source records. Keep valid unusual mixes. Plot strength against age to investigate nonlinearity.

Compare ordinary Linear Regression with KNN regression. Standardize inputs for distances and use the same scaled data for the linear baseline. Leave strength in MPa. Try k of 3, 5, 9, 15 and 25 with uniform and distance weighting. Minimize validation RMSE. Check that training scaled means are near zero for nonconstant columns. Compare a mean predictor as a sanity check.

Report test MAE and RMSE in MPa and R² for each model. MAE describes typical absolute error, RMSE penalizes large errors more and negative R² means worse squared error than predicting the test mean. Plot actual strength horizontally and predictions vertically with equal scales and a diagonal. Inspect residuals by age and strength range.

Discussion question — Why can changing a unit change KNN predictions while ordinary least squares with an intercept gives essentially the same predictions?

## 3. Flower images

Study OpenCV decoding, NumPy arrays, scikit-image HOG and scikit-learn PCA. Inventory original sizes and class folders. Decode every file, log failures, hash duplicates and inspect near copies. Compare class totals before and after filtering. Convert BGR to RGB consistently, resize to a proposed 64 × 64 and normalize to floats in [0,1]. Verify shape, range and a visual sample per class.

Compare flattened RGB (12,288 features), normalized color histograms (16 bins per channel gives 48 features) and grayscale HOG (local edge orientations). Color loses spatial arrangement and HOG loses color. Try training-fitted PCA on flattened pixels with 50 or 100 components to reduce distance computation. Record actual dimensions, explained variance and validation performance. Use identical splits and document feature scaling.

Tune Logistic Regression C over 0.1, 1 and 10, KNN neighbors over 3, 5 and 11, and K-Means cluster count over 5, 10 and 15 with a fixed number of initializations. Check convergence. Use validation macro F1 for label prediction and also examine clustering quality.

K-Means minimizes within-cluster squared distances without labels. Build a training cluster-by-class count table and assign each cluster its training majority class. Break ties with a documented fixed label order. Multiple clusters can predict the same flower. Freeze the mapping. For each unseen image, predict its nearest centroid and look up its class. Never recalculate majorities from validation or test labels.

Calculate Silhouette on the transformed samples using original cluster IDs. It compares average within-cluster distance with distance to the nearest other cluster on average. Values near 1 indicate separation, near 0 overlap and below 0 possible misassignment. It requires between 2 and n−1 distinct assigned clusters. Record the split used and report the final test score alongside the mapping and classification metrics.

Discussion question — How could well-separated color clusters still give poor species accuracy?

## 4. Arabic sentiment

Study Unicode, regular expressions, NLTK stopwords, sparse TF-IDF, Logistic Regression and LinearSVC. Confirm four sentiment labels. Exclude IDs, topic, confidence and speech-act annotations from features. Audit missing labels, empty texts and conflicting duplicate texts. Keep normalized copies together across splits.

Decode HTML entities and strip tags, links and mentions. Replace numbers and punctuation with spaces to avoid joining words. Preserve hashtag words. Remove diacritics and tatweel, normalize Alef variants and lowercase Latin fragments. Arabic has no letter case. Review stopwords and protect لا، لم، لن، ليس، مش، ما. Check that جميل and مش جميل remain distinct. Record empty outputs and consider whether losing emoji hurts sentiment detection.

Compare TF-IDF caps of 5,000 and 15,000 with unigrams and unigram-plus-bigram features. Bigrams can capture negation. Fit vocabulary and IDF on training only. Record actual sparse matrix dimensions and check for zero vectors. Tune C separately for both models over 0.1, 1 and 10. Compare balanced and default class weights using validation macro F1 so Mixed has equal influence. Inspect Mixed recall.

Discussion question — How can overall accuracy hide a failure to recognize Mixed texts?

## 5. Final evaluation and saving

For every classifier including mapped K-Means, report test accuracy, a fixed-order confusion matrix with true rows and predicted columns, and precision, recall, F1 and support for each class. Verify the matrix sums to the test count and its trace divided by that count equals accuracy. Explain common errors with examples. Keep final test observations out of tuning.

Use joblib for trusted local artifacts. Save each fitted pipeline with its input schema, feature settings, class order, versions and K-Means mapping where needed. Keep deterministic preprocessing reusable outside notebooks. Reload in a fresh process and compare validation predictions before and after saving.

Discussion question — Why must the fitted TF-IDF vocabulary travel with the classifier?

## 6. Streamlit integration

Study Streamlit tabs, forms, resource caching and file validation. Load saved artifacts once. Each tab needs a model selector, prediction button and clear result. Show eight labeled numeric inputs in training order, reject nonfinite or negative quantities and nonpositive age, warn outside training ranges and display MPa. Preview uploaded flowers, reject undecodable files and apply the same RGB transformation. Show Arabic text right to left, reject empty cleaned text and warn on zero vectors. Disable unavailable models with a useful message. Never train in the GUI.

Verify every model against a known validation example, then test missing files and invalid inputs. Capture one successful screenshot per tab.

Discussion question — What could cause a GUI prediction to differ from the notebook?

## 7. Report and optional extensions

For each part record source, raw and retained counts, split counts, class frequencies, units or image dimensions, preprocessing rationale, feature dimensions, validation trials, selection rule, chosen settings, test results and error analysis. Explain performance differences using observed errors. Rehearse a live change to k, image size or a metric using validation data.

After mandatory pipelines work, decide on bonuses before opening test results. For NumPy least squares include an intercept and compare predictions and errors with scikit-learn on identical data. For an ensemble average the two regression predictions and compare with both individual models on the same held-out samples. Check whether their validation errors tend to cancel. Keep all choices fixed for the final comparison. Document Arabic preprocessing for the language bonus.

Discussion question — Why might averaging two models with similar errors give little improvement?
