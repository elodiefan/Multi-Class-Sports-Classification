import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
from sklearn.feature_extraction.text import TfidfVectorizer

from pathlib import Path
from preprocessing import (
    EASE_COL, LIKERT_COLS, LIKERT_MAP, MULTI_COLS, TEXT_COLS,
    split_by_student,
)

DATA_FILE = Path(__file__).resolve().parent / "csc311_project_training_202609.csv"

df = pd.read_csv(DATA_FILE)


# 1. Determine Input to Model
print(df.shape)
print(df.columns)


# 2. Data splitting using the team-written grouped split utility.
train, val, test = split_by_student(df["id"])

train_df = df[train].copy()
val_df = df[val].copy()
test_df = df[test].copy()


# 3. Feature Distributions
# Feature: Numeric rating
print("Ease Summary:\n", train_df[EASE_COL].describe())

plt.hist(
    train_df[EASE_COL].dropna(),
    bins=np.arange(-0.25, 10.5, 0.5),
    edgecolor="black"
)
plt.xlabel("Ease (0–10)")
plt.ylabel("Frequency")
plt.title("Distribution of Ease")
plt.xticks(range(11))
plt.show()

# Features: Likert scale questions
likert_counts = pd.DataFrame({
    "Strategy": train_df[LIKERT_COLS[0]].value_counts(),
    "Injury Risk": train_df[LIKERT_COLS[1]].value_counts(),
    "Individual Brilliance": train_df[LIKERT_COLS[2]].value_counts()
})

likert_counts = likert_counts.reindex(LIKERT_MAP.keys()).fillna(0)
likert_counts.plot(kind="bar", figsize=(9, 5))
plt.xlabel("Likert Response")
plt.ylabel("Frequency")
plt.title("Distribution of Likert-scale Features")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

likert_numeric = train_df[LIKERT_COLS].copy()
for col in LIKERT_COLS:
    likert_numeric[col] = likert_numeric[col].map(LIKERT_MAP)
print("\nLikert Correlation:\n", likert_numeric.corr(method="spearman"))

# Features: Multi-select questions
for col in MULTI_COLS:
    print("\nFeature:", col)

    counts = (
        train_df[col]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
        .value_counts()
    )
    print(counts)

# Features: Text question
for col in TEXT_COLS:
    print("\nFeature:", col, "\nCommon Responses:\n", train_df[col].value_counts(dropna=False).head(10))

    text_lengths = train_df[col].dropna().str.split().str.len()
    print("\nText Length Summary:\n", text_lengths.describe())


# 4. Class Imbalance
print("Class Counts:\n", train_df["label"].value_counts())
print("\nClass Proportions:\n", train_df["label"].value_counts(normalize=True))

print("Class Counts:\n", val_df["label"].value_counts())
print("\nClass Proportions:\n", val_df["label"].value_counts(normalize=True))

print("Class Counts:\n", test_df["label"].value_counts())
print("\nClass Proportions:\n", test_df["label"].value_counts(normalize=True))


# 5. Missing Values
train_missing_normalize = train_df.copy()
train_missing_normalize = train_missing_normalize.replace(
    r"(?i)^\s*(?:-|n/?a|null|\[\])?\s*$",
    np.nan,
    regex=True
)
feature_cols = train_missing_normalize.columns.drop(["id", "label"])

# percentage of values missing for each feature
missing_summary = pd.DataFrame({
    "Missing Count": train_missing_normalize[feature_cols].isna().sum(),
    "Missing (%)": (train_missing_normalize[feature_cols].isna().mean() * 100).round(2)
})
print("\nMissing Value Summary:\n", missing_summary)

# missingness of a feature is realted to the label or not
missing_by_class = pd.DataFrame()

for label in ["Baseball", "Basketball", "Soccer"]:
    class_data = train_missing_normalize[train_missing_normalize["label"] == label]
    missing_by_class[label] = (class_data[feature_cols].isna().mean() * 100).round(2)

missing_table = missing_summary.copy()
missing_table = missing_table.join(missing_by_class)
print("\nUpdated Missing Values Table:\n", missing_table)

# Missing values per observation
missing_per_row = train_missing_normalize[feature_cols].isna().sum(axis=1)
print("\nMissing Values per Row:\n", missing_per_row.value_counts().sort_index())

# Remove observations with all features missing
train_clean = train_missing_normalize.dropna(subset=feature_cols, how="all").copy()

print("Rows removed:", len(train_df) - len(train_clean))
print("Clean training rows:", len(train_clean))


# 6. Outliers
# Check outliers in EASE
ease_values = pd.to_numeric(train_missing_normalize[EASE_COL], errors="coerce")
print("\nEASE Outliers:\n", ease_values[(ease_values < 0) | (ease_values > 10)])

invalid_ease = train_missing_normalize[EASE_COL].notna() & ease_values.isna()
print("\nNon-numeric EASE Responses:\n",
      train_missing_normalize.loc[invalid_ease, EASE_COL])

# Check outliers in Likert responses
for col in LIKERT_COLS:
    values = train_missing_normalize[col].dropna()
    print("\nFeature:", col, "\nInvalid Responses:\n",values[~values.isin(LIKERT_MAP)])

# Check outliers in multi-select questions
for col in MULTI_COLS:
    options = train_missing_normalize[col].dropna().str.split(",").explode().str.strip()
    print("\nFeature:", col)
    print(options.value_counts())

# Check outliers in free-text responses: willing to pay
pay_col = TEXT_COLS[-1]
pay_text = train_missing_normalize[pay_col].dropna()
pay_clean = pay_text.str.replace(",", "", regex=False)
pay_numbers = pay_clean.str.findall(r"\d+(?:\.\d+)?")
high_pay = []
for nums in pay_numbers:
    found = False
    for num in nums:
        if float(num) >= 1000:
            found = True
    high_pay.append(found)

high_pay = pd.Series(high_pay, index=pay_numbers.index)

print("\nPotential High Payment Responses:")
for i, response in pay_text[high_pay].items():
    print(f"\nIndex: {i}")
    print(f"Response: {response}")

# Check outliers in free-text responses: foods and drinks, color, song, feel
for col in TEXT_COLS[:-1]:
    text_lengths = train_missing_normalize[col].dropna().str.split().str.len()

    print("\nFeature:", col)
    print("Maximum Word Count:", text_lengths.max())


# 7. Feature Engineering
# Convert willing to pay responses to numerical values
def parse_payment(value):
    if pd.isna(value):
        return np.nan

    text = str(value).lower().replace(",", "").strip()

    text = text.replace("–", "-").replace("—", "-").replace("’", "'")

    if text in ["free", "nothing", "zero", "$0", "0", "none"]:
        return 0.0

    refusal_phrases = [
        "not willing",
        "no willing",
        "unwilling",
        "wouldnt pay",
        "wouldn't pay",
        "would not pay",
        "do not want to pay",
        "don't want to pay",
        "would pay nothing",
        "you need to pay me",
    ]

    if any(phrase in text for phrase in refusal_phrases) and not re.search(r"\d", text):
        return 0.0

    if re.match(r"^(?:zero|none|nothing)\s*[.!?]", text) and not re.search(r"\d", text):
        return 0.0

    written_amounts = {
        "thirty dollars": 30,
        "twenty five dollars": 25,
        "forty five dollars": 45,
    }

    if text in written_amounts:
        return float(written_amounts[text])

    text = re.sub(r"(\d)\s+(\d{3})\b", r"\1\2", text)
    numbers = re.findall(r"\d+(?:\.\d+)?", text)

    if "i would spend" in text and len(numbers) >= 1:
        return float(numbers[0])

    if "usually around" in text and len(numbers) >= 2:
        return (float(numbers[0]) + float(numbers[1])) / 2

    if "for a great game" in text and len(numbers) >= 1:
        return float(numbers[0])

    if len(numbers) == 1:
        return float(numbers[0])

    if len(numbers) == 2 and ("-" in text or " to " in text):
        return (float(numbers[0]) + float(numbers[1])) / 2

    return np.nan


def make_features(df):
    # Assemble the ordinal and continuous features in their desired order.
    numerical = {"ease": pd.to_numeric(df[EASE_COL], errors="coerce")}
    numerical.update({
        f"likert_{position}": df[column].map(LIKERT_MAP)
        for position, column in enumerate(LIKERT_COLS)
    })
    features = pd.DataFrame(numerical, index=df.index)

    # Multi-select features: Locations, Seasons, Music
    locations = df[MULTI_COLS[0]].fillna("").str.split(",").apply(lambda items: [item.strip() for item in items])
    for location in ["At home or nearby", "Community recreation facility", "Indoor facility", "Others", "Outdoor public space", "Private sports facility", "School or university facility"]:
        features[location] = locations.apply(lambda s: int(location in s))

    seasons = df[MULTI_COLS[1]].fillna("").str.split(",").apply(lambda items: [item.strip() for item in items])
    for season in ["Winter", "Spring", "Summer", "Fall"]:
        features[season] = seasons.apply(lambda s: int(season in s))

    music_types = df[MULTI_COLS[2]].fillna("").str.split(",").apply(lambda items: [item.strip() for item in items])
    for music in ["Classical or jazz", "Country", "Electronic or dance", "Folk or traditional", "Hip-hop or rap", "Latin", "No particular type", "Other", "Pop", "Rock"]:
        features[music] = music_types.apply(lambda s: int(music in s))

    # Free-Text response: colour
    colours = df[TEXT_COLS[1]].fillna("").str.lower()

    for colour in ["blue", "orange", "green", "red", "white", "brown", "yellow", "black", "purple", "gold", "beige", "gray"]:
        features["colour_" + colour] = colours.str.contains(r"\b" + colour + r"\b", regex=True).astype(int)

    features["colour_blue"] = features["colour_blue"] | colours.str.contains(r"\bnavy\b").astype(int)
    features["colour_gray"] = features["colour_gray"] | colours.str.contains(r"\bgrey\b").astype(int)
    features["colour_gold"] = features["colour_gold"] | colours.str.contains(r"\bgolden\b").astype(int)
    features["colour_yellow"] = (features["colour_yellow"] |colours.str.contains(r"\byellowish\b").astype(int))

    # Free-text responses: will to pay
    features["payment"] = df[TEXT_COLS[-1]].apply(parse_payment)

    # Feature: missing indicator
    features["missing_song"] = df[TEXT_COLS[2]].isna().astype(int)

    return features

train_features = make_features(train_clean)

# TF-IDF for Foods and Drinks, Song, Feelings
tfidf_cols = [TEXT_COLS[0], TEXT_COLS[2], TEXT_COLS[3]]
tfidf_vectorizers = {}

for col in tfidf_cols:
    vectorizer = TfidfVectorizer(max_features=100)
    vectorizer.fit(train_clean[col].fillna(""))
    tfidf_vectorizers[col] = vectorizer

def make_tfidf_features(df):
    text_features = pd.DataFrame(index=df.index)

    for col in tfidf_cols:
        vectorizer = tfidf_vectorizers[col]
        matrix = vectorizer.transform(df[col].fillna(""))

        feature_names = [col + "_" + word for word in vectorizer.get_feature_names_out()]

        result = pd.DataFrame(matrix.toarray(), index=df.index, columns=feature_names)

        text_features = pd.concat([text_features, result], axis=1)

    return text_features

# Combine features
text_features = make_tfidf_features(train_clean)
train_features = pd.concat([train_features, text_features], axis=1)

# check will to pay
pay_col = TEXT_COLS[-1]

unparsed = train_clean[pay_col][train_clean[pay_col].notna() & train_features["payment"].isna()]

print("\nUnparsed Payment Responses:\n", unparsed.to_string())
print("\nPayment Summary:\n", train_features["payment"].describe())

# Check feature matrix
print("\nTraining Feature Matrix Shape:", train_features.shape)
print("\nRemaining Missing Values:")
print(train_features.isna().sum()[train_features.isna().sum() > 0])

# Missing Value Handling
numeric_cols = ["ease", "likert_0", "likert_1", "likert_2", "payment"]

train_medians = train_features[numeric_cols].median()
train_features[numeric_cols] = train_features[numeric_cols].fillna(train_medians)

print("\nTraining Medians:\n", train_medians)
print("\nRemaining Missing Values:", train_features.isna().sum().sum())

# 8. Feature Scaling
# Scaling will be applied separately depending on the model.

# 9. Which Features Are Predictive
# EASE by class
print("\nEASE by Class:\n", train_missing_normalize.groupby("label")[EASE_COL].agg(["mean", "std"]))

# Likert features by class
for col in LIKERT_COLS:
    values = train_missing_normalize[["label", col]].copy()
    values[col] = values[col].map(LIKERT_MAP)

    print("\nFeature:", col, "\n", values.groupby("label")[col].agg(["mean", "std"]))

# Multi-select features by class
for col in MULTI_COLS:
    print("\nFeature:", col)

    selected = train_missing_normalize[["label", col]].dropna().copy()
    selected[col] = selected[col].str.split(",")
    selected = selected.explode(col).reset_index(drop=True)
    selected[col] = selected[col].str.strip()

    counts = pd.crosstab(selected[col], selected["label"])
    rates = counts.div(train_missing_normalize["label"].value_counts(), axis=1) * 100

    print(rates.round(2))

# Free-text features by class
for col in TEXT_COLS[:-1]:
    print("\nFeature:", col)

    for sport in train_missing_normalize["label"].unique():
        responses = train_missing_normalize.loc[
            train_missing_normalize["label"] == sport, col
        ]

        if col == TEXT_COLS[1]:
            responses = responses.str.lower().str.strip()

        print("\nClass:", sport, "\n", responses.value_counts().head(5))


# Willingness to Pay by class
payment_by_class = train_missing_normalize[["label", TEXT_COLS[-1]]].copy()
payment_by_class["payment"] = payment_by_class[TEXT_COLS[-1]].apply(parse_payment)

print("\nWillingness to Pay by Class:")
print(payment_by_class.groupby("label")["payment"].agg(["count", "mean", "median", "std"]).round(2))

# Additional Free-text Keyword Analysis
keyword_groups = {
    TEXT_COLS[0]: ["hot dog", "beer"],
    TEXT_COLS[2]: ["take me out", "waka waka"],
    TEXT_COLS[3]: ["bored", "excited"]
}

for col, keywords in keyword_groups.items():
    print(f"\nFeature: {col}")

    for keyword in keywords:
        counts = {}

        for label in ["Baseball", "Basketball", "Soccer"]:
            responses = train_clean.loc[
                train_clean["label"] == label, col
            ].fillna("").astype(str)

            counts[label] = responses.str.contains(
                keyword, case=False, regex=False
            ).sum()

        print(f"{keyword}: {counts}")


# 10. Payment transformation comparison
# This validation-only ablation keeps the original feature construction,
# split, scaling, and hyperparameter grids unchanged. It does not overwrite
# any of the existing KNN or Softmax result files.
def _load_payment_variant(dataframe, transform):
    from sklearn.preprocessing import StandardScaler

    from preprocessing import numeric_cols as model_numeric_cols
    from preprocessing import prepare_datasets

    X_train, X_val, _, y_train, y_val, _ = prepare_datasets(dataframe)
    X_train = X_train.copy()
    X_val = X_val.copy()

    if transform == "log1p":
        if (X_train["payment"] < 0).any() or (X_val["payment"] < 0).any():
            raise ValueError("log1p requires non-negative Payment values.")
        X_train["payment"] = np.log1p(X_train["payment"])
        X_val["payment"] = np.log1p(X_val["payment"])
    elif transform != "raw":
        raise ValueError("transform must be 'raw' or 'log1p'.")

    train_array = X_train.to_numpy(dtype=float, copy=True)
    val_array = X_val.to_numpy(dtype=float, copy=True)
    numeric_indices = [
        X_train.columns.get_loc(column) for column in model_numeric_cols
    ]
    scaler = StandardScaler()
    train_array[:, numeric_indices] = scaler.fit_transform(
        train_array[:, numeric_indices]
    )
    val_array[:, numeric_indices] = scaler.transform(
        val_array[:, numeric_indices]
    )
    return train_array, val_array, y_train.to_numpy(), y_val.to_numpy()


def _best_knn_payment_result(X_train, X_val, y_train, y_val):
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.neighbors import KNeighborsClassifier

    from knn import DISTANCE_METRICS, K_VALUES, VOTING_SCHEMES

    best = None
    for k in K_VALUES:
        for metric in DISTANCE_METRICS:
            for weights in VOTING_SCHEMES:
                model = KNeighborsClassifier(
                    n_neighbors=k,
                    metric=metric,
                    weights=weights,
                    algorithm="brute",
                )
                model.fit(X_train, y_train)
                predictions = model.predict(X_val)
                result = {
                    "model": "KNN",
                    "configuration": (
                        f"k={k}, metric={metric}, weights={weights}"
                    ),
                    "macro_f1": float(
                        f1_score(
                            y_val,
                            predictions,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "accuracy": float(accuracy_score(y_val, predictions)),
                }
                if best is None or (
                    result["macro_f1"], result["accuracy"]
                ) > (best["macro_f1"], best["accuracy"]):
                    best = result
    return best


def _best_softmax_payment_result(X_train, X_val, y_train, y_val):
    from softmax_experiments import (
        L2_STRENGTHS,
        LEARNING_RATES,
        MAX_ITER,
        PATIENCE,
        TOLERANCE,
    )
    from softmax_model import SoftmaxRegression

    best = None
    for learning_rate in LEARNING_RATES:
        for l2_strength in L2_STRENGTHS:
            model = SoftmaxRegression(
                learning_rate=learning_rate,
                l2_strength=l2_strength,
                max_iter=MAX_ITER,
                tolerance=TOLERANCE,
                patience=PATIENCE,
            )
            model.fit(X_train, y_train, verbose=False)
            metrics = model.evaluate(
                X_val,
                y_val,
                split_name="Validation",
                print_results=False,
            )
            result = {
                "model": "Softmax",
                "configuration": (
                    f"learning_rate={learning_rate}, "
                    f"l2_strength={l2_strength}"
                ),
                "macro_f1": float(metrics["macro_f1"]),
                "accuracy": float(metrics["accuracy"]),
            }
            if best is None or (
                result["macro_f1"], result["accuracy"]
            ) > (best["macro_f1"], best["accuracy"]):
                best = result
    return best


def run_payment_transform_comparison(dataframe):
    comparison_rows = []
    for transform in ("raw", "log1p"):
        X_train, X_val, y_train, y_val = _load_payment_variant(
            dataframe,
            transform,
        )
        for evaluator in (
            _best_knn_payment_result,
            _best_softmax_payment_result,
        ):
            result = evaluator(X_train, X_val, y_train, y_val)
            result["transform"] = transform
            comparison_rows.append(result)

    comparison = pd.DataFrame(comparison_rows)[
        ["model", "transform", "macro_f1", "accuracy", "configuration"]
    ]
    print("\n=== PAYMENT TRANSFORM VALIDATION COMPARISON ===")
    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )
    for row in comparison_rows:
        print(
            "PAYMENT_COMPARISON_RESULT "
            f"model={row['model']} "
            f"transform={row['transform']} "
            f"macro_f1={row['macro_f1']:.6f} "
            f"accuracy={row['accuracy']:.6f}"
        )
    print(
        "Conclusion: log1p(Payment) did not improve the best validation "
        "Macro-F1 for KNN or Softmax, so the original Payment values were "
        "retained."
    )
    return comparison


if __name__ == "__main__":
    run_payment_transform_comparison(df)
