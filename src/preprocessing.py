import numpy as np
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_FILE = "csc311_project_training_202609.csv"

EASE_COL = "How easy do you think it would be for someone with no prior experience to start playing this sport recreationally? Rate it on a scale from 0 to 10, where 0 means extremely difficult and 10 means extremely easy."

LIKERT_COLS = list((
    'Success in this sport depends heavily on strategy and planning.',
    'Players must be comfortable with a high risk of injury.',
    'Individual brilliance can outweigh teamwork in this sport.',
))
LIKERT_MAP = dict(zip((
    "Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree",
), range(1, 6)))

MULTI_COLS = [
    "Where might you play this sport?",
    "During which seasons would you be most likely to play this sport recreationally in Toronto?",
    "What types of music do you most associate with this sport?",
]

TEXT_COLS = [
    "What foods and drinks do you associate with watching this sport in the place or culture you know best?",
    "What colour do you associate with this sport?",
    "Which song do you associate with this sport?",
    "How do you feel when you watch this sport?",
    "How much would you be willing to pay for a decent seat at a professional competition of this sport?",
]

numeric_cols = ["ease", "likert_0", "likert_1", "likert_2", "payment"]
tfidf_cols = [TEXT_COLS[0], TEXT_COLS[2], TEXT_COLS[3]]


# Keep all responses from one participant together across data partitions.
# Independently implemented for the public release (no starter-code copy).
def split_by_student(ids, val_frac=0.2, test_frac=0.3, seed=42):
    """Create repeatable, group-disjoint train/validation/test masks."""
    if not (0 <= val_frac <= 1 and 0 <= test_frac <= 1 and val_frac + test_frac <= 1):
        raise ValueError("The holdout fractions must sum to at most one.")
    id_series = pd.Series(ids, copy=False)
    shuffled = np.random.default_rng(seed).permutation(pd.unique(id_series))
    test_count = int(test_frac * len(shuffled))
    validation_count = int(val_frac * len(shuffled))
    testing, validating, training = np.split(shuffled, [test_count, test_count + validation_count])
    return (id_series.isin(training), id_series.isin(validating), id_series.isin(testing))


# Missing Value Normalization
def normalize_missing(df):
    result = df.copy()
    result = result.replace(
        r"(?i)^\s*(?:-|n/?a|null|\[\])?\s*$",
        np.nan,
        regex=True
    )
    return result


# Payment Parsing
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


# Feature Engineering
def make_features(df):
    features = pd.DataFrame(index=df.index)

    # Numerical rating
    features["ease"] = pd.to_numeric(df[EASE_COL], errors="coerce")

    # Likert scale
    for i, col in enumerate(LIKERT_COLS):
        features[f"likert_{i}"] = df[col].map(LIKERT_MAP)

    # Multi-select: Locations
    locations = (
        df[MULTI_COLS[0]]
        .fillna("")
        .astype(str)
        .str.split(",")
        .apply(lambda items: [item.strip() for item in items])
    )

    for location in [
        "At home or nearby",
        "Community recreation facility",
        "Indoor facility",
        "Others",
        "Outdoor public space",
        "Private sports facility",
        "School or university facility"
    ]:
        features[location] = locations.apply(lambda s: int(location in s))

    # Multi-select: Seasons
    seasons = (
        df[MULTI_COLS[1]]
        .fillna("")
        .astype(str)
        .str.split(",")
        .apply(lambda items: [item.strip() for item in items])
    )

    for season in ["Winter", "Spring", "Summer", "Fall"]:
        features[season] = seasons.apply(lambda s: int(season in s))

    # Multi-select: Music
    music_types = (
        df[MULTI_COLS[2]]
        .fillna("")
        .astype(str)
        .str.split(",")
        .apply(lambda items: [item.strip() for item in items])
    )

    for music in [
        "Classical or jazz",
        "Country",
        "Electronic or dance",
        "Folk or traditional",
        "Hip-hop or rap",
        "Latin",
        "No particular type",
        "Other",
        "Pop",
        "Rock"
    ]:
        features[music] = music_types.apply(lambda s: int(music in s))

    # Colour
    colours = df[TEXT_COLS[1]].fillna("").astype(str).str.lower()

    for colour in [
        "blue", "orange", "green", "red", "white", "brown",
        "yellow", "black", "purple", "gold", "beige", "gray"
    ]:
        features["colour_" + colour] = colours.str.contains(
            r"\b" + colour + r"\b", regex=True
        ).astype(int)

    features["colour_blue"] = (
        features["colour_blue"] |
        colours.str.contains(r"\bnavy\b").astype(int)
    )

    features["colour_gray"] = (
        features["colour_gray"] |
        colours.str.contains(r"\bgrey\b").astype(int)
    )

    features["colour_gold"] = (
        features["colour_gold"] |
        colours.str.contains(r"\bgolden\b").astype(int)
    )

    features["colour_yellow"] = (
        features["colour_yellow"] |
        colours.str.contains(r"\byellowish\b").astype(int)
    )

    # Willingness to Pay
    features["payment"] = df[TEXT_COLS[-1]].apply(parse_payment)

    # Missing song indicator
    features["missing_song"] = df[TEXT_COLS[2]].isna().astype(int)

    return features


# TF-IDF Feature Engineering
def fit_tfidf_vectorizers(train_df):
    vectorizers = {}

    for col in tfidf_cols:
        vectorizer = TfidfVectorizer(max_features=100)
        vectorizer.fit(train_df[col].fillna("").astype(str))
        vectorizers[col] = vectorizer

    return vectorizers


def make_tfidf_features(df, vectorizers):
    text_features = pd.DataFrame(index=df.index)

    for col in tfidf_cols:
        vectorizer = vectorizers[col]
        matrix = vectorizer.transform(df[col].fillna("").astype(str))

        feature_names = [
            col + "_" + word
            for word in vectorizer.get_feature_names_out()
        ]

        result = pd.DataFrame(
            matrix.toarray(),
            index=df.index,
            columns=feature_names
        )

        text_features = pd.concat([text_features, result], axis=1)

    return text_features


def combine_features(df, vectorizers):
    basic_features = make_features(df)
    text_features = make_tfidf_features(df, vectorizers)

    features = pd.concat([basic_features, text_features], axis=1)

    return features


#
def prepare_datasets(df):
    train_mask, val_mask, test_mask = split_by_student(df["id"])

    train_df = normalize_missing(df[train_mask])
    val_df = normalize_missing(df[val_mask])
    test_df = normalize_missing(df[test_mask])

    feature_cols = train_df.columns.drop(["id", "label"])

    train_clean = train_df.dropna(subset=feature_cols, how="all").copy()

    vectorizers = fit_tfidf_vectorizers(train_clean)

    train_features = combine_features(train_clean, vectorizers)
    val_features = combine_features(val_df, vectorizers)
    test_features = combine_features(test_df, vectorizers)

    train_medians = train_features[numeric_cols].median()

    for features in [train_features, val_features, test_features]:
        features[numeric_cols] = features[numeric_cols].fillna(
            train_medians
        )

    val_features = val_features.reindex(columns=train_features.columns)
    test_features = test_features.reindex(columns=train_features.columns)

    y_train = train_clean["label"]
    y_val = val_df["label"]
    y_test = test_df["label"]

    return (train_features, val_features, test_features, y_train, y_val, y_test)


if __name__ == "__main__":
    df = pd.read_csv(DATA_FILE)

    (train_features, val_features, test_features, y_train, y_val, y_test) = prepare_datasets(df)
