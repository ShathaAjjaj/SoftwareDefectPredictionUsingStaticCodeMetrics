# Software Defect Prediction Using Static Code Metrics

This project compares five supervised learning models for predicting whether a file version in the GitHub Pull Request (GHPR) dataset is defective. Each pair contains a defective version before a fix and a clean version after the fix. The evaluation measures performance on individual versions and checks how often a model correctly classifies both versions of the same file.

## Project files

| File | Contents |
| --- | --- |
| [EDA_GHPR.ipynb](EDA_GHPR.ipynb) | Exploratory data analysis, including data quality checks, feature distributions, and correlations. |
| [EDA_GHPR.pdf](EDA_GHPR.pdf) | PDF export of the exploratory notebook with saved outputs. |
| [SoftwareDefectPredictionCode.ipynb](SoftwareDefectPredictionCode.ipynb) | Data cleaning, grouped evaluation, model training, statistical comparison, and feature analysis. |
| [SoftwareDefectPredictionCode.pdf](SoftwareDefectPredictionCode.pdf) | PDF export of the modeling notebook with saved results and figures. |

## Dataset

Both notebooks expect a file named `GHPR_dataset.csv` in the same directory. Obtain the original GHPR CSV separately. The dataset was supplied to the notebooks as a local input and is required to rerun them.

The raw data contains **6,052 file versions in 3,026 pairs**. Each row has 21 static code metrics, a `SHA` identifier, and a binary `defect` label. The target is `1` for a defective pre-fix version and `0` for its clean post-fix counterpart. The metrics describe properties such as code size (`loc`), coupling (`cbo`), inheritance depth (`dit`), and the number of static invocations (`nosi`).

The modeling notebook derives a shared pair ID by removing the final character of `SHA`. It excludes `SHA` and the pair ID from the model inputs. It detects duplicate feature vectors across the 21 metrics and removes all affected pairs in full so that each retained pair contains both versions. This removes 340 pairs.

| Data used for modeling | File versions | Pairs |
| --- | ---: | ---: |
| Cleaned dataset | 5,372 | 2,686 |
| Training set | 4,296 | 2,148 |
| Held-out test set | 1,076 | 538 |

## How to run

1. Download or clone the repository and place `GHPR_dataset.csv` beside both notebooks.
2. In that directory, create a Python virtual environment and install the dependencies. Choose a Python version supported by TensorFlow on your platform.

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install jupyterlab pandas numpy matplotlib seaborn scikit-learn scipy xgboost tensorflow scikeras shap ipywidgets
   python -m jupyter lab
   ```

   On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` to activate the environment.

3. Open `EDA_GHPR.ipynb` and run all cells to reproduce the exploratory plots. Then open `SoftwareDefectPredictionCode.ipynb` and run all cells for the modeling results. Both notebooks read the original CSV directly, so you can also run the modeling notebook by itself.

Grid search and SHAP can take time. The PDFs provide saved outputs for readers who want to inspect the results directly.

## Methodology

1. **Explore the data.** Inspect the schema, target balance, missing values, and duplicate rows. Compare raw and `log1p`-transformed feature distributions and examine Spearman correlations.
2. **Split by pair.** Use `GroupShuffleSplit` to reserve approximately 20% of the pairs for testing, with zero pair overlap between training and testing. Grouping keeps both versions of a file together.
3. **Tune the models.** Compare Logistic Regression, Decision Tree, Random Forest, XGBoost, and a multilayer perceptron (MLP). Use grid search with five-fold stratified grouped cross-validation on the training set. Select hyperparameters by mean validation F1-score. The notebook uses pipelines for the models that need feature transformations or scaling.
4. **Evaluate on the held-out set.** Report accuracy, precision, recall, F1-score, and ROC-AUC. Review confusion matrices, ROC curves, and outcomes for complete pairs.
5. **Compare and interpret the leading models.** Use whole-pair bootstrap resampling and an exact McNemar test to compare Random Forest and XGBoost. Use permutation importance, SHAP, and retraining without `nosi` to study feature reliance.

## Results

The values below come from the saved modeling notebook outputs. CV F1 is the mean validation score across the five training folds. The remaining metrics are calculated on the held-out test set.

| Model | CV F1 | Accuracy | Precision | Recall | Test F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8023 | 0.7928 | 0.7595 | 0.8569 | 0.8052 | 0.8467 |
| Decision Tree | 0.8080 | 0.8076 | 0.7849 | 0.8476 | 0.8150 | 0.8408 |
| Random Forest | 0.8236 | 0.8178 | 0.7889 | 0.8680 | 0.8265 | **0.8578** |
| XGBoost | **0.8238** | **0.8188** | **0.7922** | 0.8643 | **0.8267** | 0.8568 |
| MLP | 0.8007 | 0.7816 | 0.7342 | **0.8829** | 0.8017 | 0.8457 |

XGBoost had the highest test F1-score, while Random Forest had the highest ROC-AUC. MLP caught the largest share of defective versions, with a recall of 0.8829. Its precision of 0.7342 reflects the additional clean versions it flagged as defective.

### Pair-level performance

A prediction counts as correct for the whole pair when the model assigns `1` to the defective version and `0` to the fixed version.

| Model | Both versions correct | Both predicted defective | Both predicted clean | Labels reversed |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 338 (62.8%) | 123 | 54 | 23 |
| Decision Tree | 355 (66.0%) | 101 | 58 | 24 |
| Random Forest | **364 (67.7%)** | 103 | 49 | 22 |
| XGBoost | **364 (67.7%)** | 101 | 52 | 21 |
| MLP | 326 (60.6%) | 149 | 40 | 23 |

Across 5,000 paired bootstrap resamples, the 95% confidence interval for the test F1 difference between XGBoost and Random Forest was **[−0.0059, 0.0060]**. In the exact McNemar test on pair-level correctness, each model correctly classified both versions in six pairs that the other model missed, yielding **p = 1.0000**. These results provide little evidence of a difference between the two models on this split.

### Feature importance

Permutation importance ranked `nosi` first for Random Forest and XGBoost. SHAP was used to inspect individual predictions and summarize feature contributions across correct and incorrect predictions. Retraining with the same hyperparameters after removing `nosi` reduced test F1 from **0.8265 to 0.7038** for Random Forest and from **0.8267 to 0.6909** for XGBoost. Both models produced more false positives and false negatives after the feature was removed.

## Scope and future work

The reported results come from one grouped split of the cleaned GHPR dataset. Evaluation on completely unseen repositories would help assess how well the models generalize across projects. Threshold analysis could quantify how many extra defects each model catches for a given increase in false positives. Feature stability across folds and repositories would help assess whether the reliance on `nosi` persists in other settings.
