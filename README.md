# Titanic Survival Prediction: Preprocessing, Feature Engineering and Pipeline

**Course:** YZM719 Data Driven Modeling and Analysis, Week 6 Assignment
**Language:** Python 3 (pandas, scikit-learn, seaborn, matplotlib)
**Dataset:** Titanic, the version bundled with seaborn (891 passengers, 15 columns)

This project predicts whether a Titanic passenger survived. The main goal is not the highest score. The goal is a clean workflow: split the data first, build new features, put every preprocessing step inside a scikit-learn `Pipeline`, compare against a baseline, and avoid data leakage at every stage.

---

## Contents

1. [Project files](#project-files)
2. [How to run](#how-to-run)
3. [Workflow overview](#workflow-overview)
4. [Understanding the data](#1-understanding-the-data)
5. [Leakage and redundant columns](#2-leakage-and-redundant-columns)
6. [Train / test split](#3-train--test-split)
7. [Feature engineering](#4-feature-engineering)
8. [ColumnTransformer and Pipeline](#5-columntransformer-and-pipeline)
9. [Models](#6-models)
10. [Results](#7-results)
11. [Cross-validation](#8-stratified-5-fold-cross-validation)
12. [Ablation study](#9-ablation-do-the-new-features-help)
13. [Conclusions](#10-conclusions)
14. [Next steps](#11-next-steps)

---

## Project files

| File | Description |
|---|---|
| `YZM719_Hafta6_Odev.ipynb` | Main notebook with code and explanations (Turkish) |
| `YZM719_Hafta6_Odev.pdf` | PDF export of the notebook |
| `make_figures.py` | Script that reproduces every chart in this README |
| `images/` | Charts used in this README |

## How to run

**Option A: Google Colab (no setup)**
Open [colab.research.google.com](https://colab.research.google.com), choose *File → Upload notebook*, select `YZM719_Hafta6_Odev.ipynb`, then *Runtime → Run all*.

**Option B: Local**

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas seaborn scikit-learn matplotlib jupyter
jupyter notebook YZM719_Hafta6_Odev.ipynb

# optional: rebuild the charts in images/
python make_figures.py
```

All random steps use `random_state=42`, so the results can be repeated.

---

## Workflow overview

```mermaid
flowchart LR
    A[(Titanic<br/>891 rows)] --> B[Drop leaky and<br/>duplicate columns]
    B --> C{Stratified split<br/>80 / 20}
    C -->|712 rows| D[Training set]
    C -->|179 rows| E[Test set]
    D --> F[Pipeline.fit]
    F --> G[5-fold CV<br/>on training set]
    F --> H[Fitted pipeline]
    E --> I[Pipeline.predict]
    H --> I
    I --> J[Metrics:<br/>Accuracy, Precision,<br/>Recall, F1, ROC-AUC]
```

The test set is touched only once, at the very end. Everything that learns from data (medians, means, standard deviations, category lists) learns from the training set only.

---

## 1. Understanding the data

The target column is `survived` (0 = did not survive, 1 = survived). It has two classes, so this is a **binary classification** problem.

<p align="center">
  <img src="images/target_distribution.png" width="420" alt="Target distribution">
</p>

About 62% of passengers did not survive and 38% did. The classes are a little unbalanced. Because of this:

- Accuracy alone can be misleading. A model that says "did not survive" for everyone already gets about 62% accuracy.
- F1, recall and ROC-AUC are reported as well.
- The split uses `stratify=y`, so both sets keep the same class ratio.

### Missing values

<p align="center">
  <img src="images/missing_values.png" width="560" alt="Missing values per column">
</p>

| Column | Missing | How it is handled |
|---|---|---|
| `deck` | 77.2% | Too sparse to fill. Turned into a 0/1 flag `has_deck`. |
| `age` | 19.9% | Filled with the training median inside the pipeline. |
| `embarked` | 0.2% (2 rows) | Filled with the most frequent value inside the pipeline. |

### Quick look at the main patterns

![EDA overview](images/eda_overview.png)

Women and first class passengers survived at much higher rates. Young children also had a better chance. These are the patterns the models should pick up.

---

## 2. Leakage and redundant columns

The seaborn version of the dataset contains some columns that must **not** go into the model.

| Column | Reason for removal |
|---|---|
| `alive` | The same as `survived`, written as "yes"/"no". Keeping it is **target leakage**: the score would be close to 100% while the model learns nothing useful. |
| `class` | Same information as `pclass`. |
| `embark_town` | Same information as `embarked` (S/C/Q vs. town name). |
| `who`, `adult_male` | Already derived from `sex` and `age`. Removed to avoid overlap with our own features. |
| `alone` | Identical to our `is_alone` feature, which we build ourselves. |
| `deck` | 77% missing. Kept only as the `has_deck` flag. |

```mermaid
flowchart LR
    subgraph Removed
        direction TB
        r1[alive]:::bad
        r2[class]
        r3[embark_town]
        r4[who / adult_male]
        r5[alone]
        r6[deck]
    end
    subgraph Kept
        direction TB
        k1[pclass]
        k2[sex]
        k3[age]
        k4[sibsp / parch]
        k5[fare]
        k6[embarked]
        k7[has_deck]
    end
    r6 -. turned into .-> k7
    classDef bad fill:#f4cccc,stroke:#c0504d
```

---

## 3. Train / test split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
```

| Set | Rows | Survival rate |
|---|---|---|
| Train | 712 | 0.383 |
| Test | 179 | 0.385 |

The split happens **before** any preprocessing. If the imputer or scaler saw the test rows, information from the test set would leak into training.

---

## 4. Feature engineering

Four new features were added:

| New feature | Formula | Why |
|---|---|---|
| `family_size` | `sibsp + parch + 1` | Combines two family columns into one easy to read number. |
| `is_alone` | `family_size == 1` | Travelling alone has a non-linear effect. A 0/1 flag lets a linear model catch this jump. |
| `fare_per_person` | `log1p(fare / family_size)` | `fare` is often a group ticket. Price per person reflects wealth better. `log1p` reduces the strong right skew. |
| `has_deck` | `deck` is not null | Passengers with a cabin record were mostly upper class. Here the missing value itself carries information. |

The first three are created by a `FunctionTransformer`, so they run **inside** the pipeline:

```python
def add_features(X):
    X = X.copy()
    X["family_size"] = X["sibsp"] + X["parch"] + 1
    X["is_alone"] = (X["family_size"] == 1).astype(int)
    X["fare_per_person"] = np.log1p(X["fare"] / X["family_size"])
    return X

feature_engineer = FunctionTransformer(add_features)
```

These features are computed row by row and do not learn any statistics from the data, so they carry no leakage risk.

### Do the new features relate to survival? (training data only)

![Engineered features](images/engineered_features.png)

- Passengers travelling **alone** survived at **30%**, those **with family** at **51%**.
- Survival rises from family size 1 to 4, then drops sharply for large families (5 and above).
- Survivors have a clearly higher `fare_per_person` on average.

---

## 5. ColumnTransformer and Pipeline

Each group of columns gets its own treatment:

| Group | Columns | Steps | Why |
|---|---|---|---|
| Numeric | `age`, `fare_per_person`, `family_size`, `sibsp`, `parch` | Median imputer → `StandardScaler` | `age` is 20% missing. The median is less affected by outliers than the mean. Logistic regression is sensitive to scale. |
| Categorical | `sex`, `embarked`, `pclass` | Most frequent imputer → `OneHotEncoder` | `pclass` looks numeric, but the distance between classes has no real meaning. `handle_unknown="ignore"` avoids errors on unseen categories. |
| Binary | `is_alone`, `has_deck` | Passthrough | Already 0/1. Scaling adds nothing. |

### Pipeline structure

```mermaid
flowchart TB
    IN[/"Raw X<br/>pclass, sex, age, sibsp, parch,<br/>fare, embarked, has_deck"/] --> FE

    subgraph PIPE["Pipeline"]
        direction TB
        FE["① features<br/>FunctionTransformer(add_features)<br/>+ family_size, is_alone, fare_per_person"]

        subgraph CT["② preprocess: ColumnTransformer"]
            direction LR
            subgraph NUM["num"]
                direction TB
                n1["SimpleImputer<br/>(median)"] --> n2["StandardScaler"]
            end
            subgraph CAT["cat"]
                direction TB
                c1["SimpleImputer<br/>(most_frequent)"] --> c2["OneHotEncoder<br/>(handle_unknown=ignore)"]
            end
            subgraph BIN["bin"]
                direction TB
                b1["passthrough"]
            end
        end

        M["③ model<br/>Dummy / LogisticRegression / RandomForest"]
        FE --> CT
        CT --> M
    end

    M --> OUT[/"Prediction<br/>0 or 1"/]
```

```python
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, num_features),
    ("cat", categorical_pipe, cat_features),
    ("bin", "passthrough", bin_features),
], remainder="drop")

def make_pipeline(model):
    return Pipeline([
        ("features",   feature_engineer),
        ("preprocess", preprocessor),
        ("model",      model),
    ])
```

After preprocessing the model sees **15 columns**:

```
num__age, num__fare_per_person, num__family_size, num__sibsp, num__parch,
cat__sex_female, cat__sex_male,
cat__embarked_C, cat__embarked_Q, cat__embarked_S,
cat__pclass_1, cat__pclass_2, cat__pclass_3,
bin__is_alone, bin__has_deck
```

### Why a Pipeline?

```mermaid
sequenceDiagram
    participant Tr as Training set
    participant P as Pipeline
    participant Te as Test / new data
    Tr->>P: fit()
    Note over P: learns medians, mean/std,<br/>category lists, model weights
    Te->>P: predict()
    Note over P: applies the same steps<br/>with the values learned above
    P-->>Te: predictions
```

- The same steps run in the same order on train, test and any new data.
- During cross-validation the whole pipeline is refit inside each fold, so no fold leaks into another.
- One object holds everything, which makes it easy to save and reuse.

---

## 6. Models

| Model | Role |
|---|---|
| `DummyClassifier(strategy="most_frequent")` | **Baseline.** Always predicts "did not survive". Real models must beat it clearly. |
| `LogisticRegression(max_iter=1000)` | Simple linear model. Easy to read through its coefficients. |
| `RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3)` | Tree ensemble. Can model non-linear effects and interactions such as sex × pclass. |

All three use the same `make_pipeline(...)`, so the comparison is fair.

---

## 7. Results

### Test set (179 passengers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (Dummy) | 0.615 | 0.000 | 0.000 | 0.000 | 0.500 |
| **Logistic Regression** | **0.810** | 0.769 | **0.725** | **0.746** | **0.839** |
| Random Forest | 0.788 | **0.772** | 0.638 | 0.698 | 0.830 |

![Model comparison](images/model_comparison.png)

### Confusion matrices

![Confusion matrices](images/confusion_matrices.png)

- The baseline puts every passenger in class 0. It finds none of the survivors.
- Logistic Regression finds more survivors (higher recall) than Random Forest.
- Random Forest is more cautious: similar precision, but it misses more survivors.

### ROC curves

<p align="center">
  <img src="images/roc_curves.png" width="460" alt="ROC curves">
</p>

Both real models are well above the diagonal (random guessing). Their curves are close to each other.

### What drives the predictions?

![Feature effects](images/feature_effects.png)

**Logistic Regression (left):** blue bars raise the chance of survival, red bars lower it.
- Strongest positive: `sex_female`, `has_deck`
- Strongest negative: `sex_male`, `pclass_3`, `is_alone`, `age`

**Random Forest (right):** `sex` is by far the most important split, followed by `fare_per_person` and `age`. Two of the top five features (`fare_per_person`, `has_deck`) are ones we built ourselves.

---

## 8. Stratified 5-fold cross-validation

A single train/test split can be lucky or unlucky. Stratified 5-fold CV was run on the **training set only**. The test set stays untouched.

```mermaid
flowchart LR
    subgraph TRAIN["Training set (712 rows)"]
        direction TB
        f1["Fold 1: 🟦🟦🟦🟦🟥"]
        f2["Fold 2: 🟦🟦🟦🟥🟦"]
        f3["Fold 3: 🟦🟦🟥🟦🟦"]
        f4["Fold 4: 🟦🟥🟦🟦🟦"]
        f5["Fold 5: 🟥🟦🟦🟦🟦"]
    end
    TRAIN --> AVG["Mean ± std<br/>of 5 scores"]
    TEST["Test set (179 rows)<br/>kept aside"]:::hold
    classDef hold fill:#eeeeee,stroke:#999,stroke-dasharray: 4 3
```
🟦 = fit the pipeline, 🟥 = score the pipeline

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Baseline (Dummy) | 0.617 ± 0.003 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| Logistic Regression | 0.805 ± 0.022 | 0.739 ± 0.026 | 0.866 ± 0.024 |
| Random Forest | 0.819 ± 0.021 | 0.749 ± 0.023 | 0.880 ± 0.027 |

![CV results](images/cv_results.png)

In CV the order flips: Random Forest is slightly ahead. But the gap (about 0.01) is smaller than the fold-to-fold standard deviation (0.02 to 0.03). On this dataset the two models perform about the same.

---

## 9. Ablation: do the new features help?

The same Logistic Regression was trained twice with 5-fold CV:

- **Raw features:** `age`, `fare`, `sibsp`, `parch`, `sex`, `embarked`, `pclass`
- **Engineered features:** the full pipeline above

| Features | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Raw | 0.802 | 0.730 | 0.853 |
| Engineered | **0.805** | **0.739** | **0.866** |

![Ablation](images/ablation.png)

The gain is small but consistent across all three metrics.

---

## 10. Conclusions

1. **Accuracy alone is not enough.** The baseline gets 61.5% accuracy with F1 = 0 and ROC-AUC = 0.50. It has no skill at all.
2. **Both models beat the baseline by a wide margin.** On the test set Logistic Regression reached 0.810 accuracy, 0.746 F1 and 0.839 ROC-AUC.
3. **Logistic Regression vs. Random Forest is close.** LR wins on the test set, RF wins slightly in CV, and the gap is within one standard deviation.
4. **Logistic Regression is the preferred choice here.** It is simpler, easier to explain, and gave a better balance of precision and recall on the test set. Its coefficients match the known story: women, upper class passengers and those with a cabin record survived more often.
5. **Feature engineering helped.** CV ROC-AUC rose from 0.853 to 0.866 and F1 from 0.730 to 0.739.
6. **The most important preprocessing decision was removing `alive`.** It is a copy of the target. All imputing, scaling and encoding happen inside the pipeline and are fitted on training data only, so neither the test score nor the CV scores contain leakage.

## 11. Next steps

- Extract a passenger title (Mr, Mrs, Miss, Master) from the `name` column of the Kaggle version.
- Tune hyperparameters with `GridSearchCV` on the full pipeline.
- Move the decision threshold to favour recall if missing a survivor is more costly.
- Try gradient boosting models (for example `HistGradientBoostingClassifier`).

---

<sub>Note: charts in this README were produced by `make_figures.py`, which repeats the notebook's steps. Small differences in the third decimal place compared with the notebook can appear between scikit-learn versions.</sub>
