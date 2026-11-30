# Sports Classification from Survey Responses

An introductory machine-learning project comparing **k-nearest neighbours**, **decision trees**, **random forests**, and a **NumPy-based multiclass Softmax regression** on survey responses about three sports: Baseball, Basketball, and Soccer.

This is a **public-source-only** release. The instructor-provided training data, course starter code, fitted prediction artifacts, and any participant-level results **are not included**.

## Project overview

The original study analyzed 870 labeled survey responses from 290 students. Participants answered questions about ease of entry, strategy, injury risk, individual skill, locations and seasons, associated music, food, color, feelings, and ticket prices.

The team's pipeline converts survey responses into 339 features, including numeric and ordinal encodings, binary multi-select indicators, and text TF–IDF representations. Students were grouped before splitting to avoid putting responses from the same participant in different splits. Learned preprocessing parameters were fitted using training rows only during model selection.

## Methods and reported results

| Model | Validation macro-F1 |
| --- | ---: |
| KNN | 86.0% |
| Decision Tree | 85.5% |
| Random Forest | **94.8%** |
| Softmax Regression | 92.0% |

The selected **500-tree Random Forest** achieved **88.51% accuracy** on the held-out internal test split *before* the final refit. The team subsequently retrained the locked model and preprocessing pipeline on all **863 usable** labeled responses for course submission. That refitted model is **not distributed** here. The original report estimated **88.5%** accuracy on the separate, unseen course test set; this is a forecast, not a measured result.

Repeated five-by-five student-grouped cross-validation was used **after** hyperparameter selection as a stability analysis, **not** for tuning. It is not an independent test estimate because validation participants influenced model selection.

## Repository contents

- `src/preprocessing.py`: survey feature engineering and group-disjoint splitting (public-release version; no copied baseline helper).
- `src/knn.py`, `src/decision_tree.py`, `src/random_forest.py`: model experiments and tuning.
- `src/softmax_model.py`, `src/softmax_experiments.py`: implementation and experiment scripts for multiclass Softmax regression.
- `src/repeated_grouped_cv.py`: post-selection grouped-CV evaluation and error analysis.
- `src/data_exploration.py`: exploratory feature analyses; needs the authorized local CSV.
- `src/train_final_model.py`: optional refit/export workflow for authorized local use only.
- `src/prediction_template.py`: **empty inference template only**; it contains no trained model or fitted preprocessing state and cannot predict as provided.
- `tests/`: synthetic-data checks that do not require the private training CSV.
- `figures/rf_tuning_curve.png` shows aggregate Random Forest validation scores across tuning settings.
- `check_public_release.py`: lightweight audit for accidental restricted additions.

![Random Forest validation macro-F1 by tree count and maximum depth](figures/rf_tuning_curve.png)

## Setup

Use Python 3.10+ (the reported experiments used Python 3.11.7).

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python check_public_release.py
```

Experiments on the original survey **cannot be reproduced from this public repository alone**, because the survey data is intentionally not distributed. For authorized local use, obtain the data from the course staff and place it beside the scripts in `src/`; it must remain outside Git tracking. The Random Forest plotting script also expects locally generated tuning results. Keep local analysis logs, generated plots, and model exports out of Git.

## Publication and academic-integrity notes

- **Do not upload** course-provided starter code, survey response files, participant IDs, participant-level predictions, or fitted model/preprocessing parameters.
- The public release replaces the course-provided student-splitting helper with a new implementation, removes any copied split-helper blocks, substitutes fixed selected configurations for saved private experiment outputs, and substitutes a model-free inference template for the fitted predictor. It is intended to demonstrate the team's methods, not to be an identical reproduction of the course submission.
- Review the release with all teammates and follow any course publication and academic-integrity requirements **before** making it public.
- No open-source license is included. The team should agree on permissions before adding one.
- A `.gitignore` helps prevent accidental commits, but **cannot erase data committed in a previous Git revision**. Start with a clean repository and run the release checker before the first commit.
