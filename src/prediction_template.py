"""Standalone CSC311 sports classification inference module.

The predict_all(filename) function reads survey responses from a CSV file
and returns predicted sport labels in the original row order. The trained Random Forest and fitted preprocessing are intentionally absent
in this public template; local refitting fills the parameter placeholders.
"""

import base64
import io
import json
import re
import zlib

import numpy as np
import pandas as pd


# Public source-only placeholder; fitted parameters are not distributed.
# The local training/export workflow writes parameters only after refitting.
# BEGIN EMBEDDED PARAMETERS
# Empty by design. Run src/train_final_model.py locally with authorized data.
_EMBEDDED_RF = ()
_EMBEDDED_PREPROCESSOR = ""
# END EMBEDDED PARAMETERS

EASE_COL = "How easy do you think it would be for someone with no prior experience to start playing this sport recreationally? Rate it on a scale from 0 to 10, where 0 means extremely difficult and 10 means extremely easy."
LIKERT_COLS = list((
    'Success in this sport depends heavily on strategy and planning.',
    'Players must be comfortable with a high risk of injury.',
    'Individual brilliance can outweigh teamwork in this sport.',
))
LIKERT_MAP = dict(zip((
    'Strongly disagree', 'Disagree', 'Neutral', 'Agree', 'Strongly agree',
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
NUMERIC_COLS = ["ease", "likert_0", "likert_1", "likert_2", "payment"]
LOCATIONS = [
    "At home or nearby", "Community recreation facility", "Indoor facility",
    "Others", "Outdoor public space", "Private sports facility",
    "School or university facility",
]
SEASONS = ["Winter", "Spring", "Summer", "Fall"]
MUSIC_TYPES = [
    "Classical or jazz", "Country", "Electronic or dance", "Folk or traditional",
    "Hip-hop or rap", "Latin", "No particular type", "Other", "Pop", "Rock",
]
COLOURS = [
    "blue", "orange", "green", "red", "white", "brown", "yellow",
    "black", "purple", "gold", "beige", "gray",
]
_MISSING_RE = r"(?i)^\s*(?:-|n/?a|null|\[\])?\s*$"
_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")  # Tokenize words with at least two Unicode word characters.


def _parse_payment(value):
    """Convert payment responses to numerical amounts using fitted preprocessing rules."""
    if pd.isna(value):
        return np.nan
    text = str(value).lower().replace(",", "").strip()
    text = text.replace("–", "-").replace("—", "-").replace("’", "'")
    if text in ["free", "nothing", "zero", "$0", "0", "none"]:
        return 0.0
    refusal_phrases = [
        "not willing", "no willing", "unwilling", "wouldnt pay",
        "wouldn't pay", "would not pay", "do not want to pay",
        "don't want to pay", "would pay nothing", "you need to pay me",
    ]
    if any(phrase in text for phrase in refusal_phrases) and not re.search(r"\d", text):
        return 0.0
    if re.match(r"^(?:zero|none|nothing)\s*[.!?]", text) and not re.search(r"\d", text):
        return 0.0
    written_amounts = {
        "thirty dollars": 30, "twenty five dollars": 25, "forty five dollars": 45,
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


def _basic_features(df):
    features = pd.DataFrame(index=df.index)
    features["ease"] = pd.to_numeric(df[EASE_COL], errors="coerce")
    for i, col in enumerate(LIKERT_COLS):
        features[f"likert_{i}"] = df[col].map(LIKERT_MAP)
    for col, labels in zip(MULTI_COLS, [LOCATIONS, SEASONS, MUSIC_TYPES]):
        selections = df[col].fillna("").astype(str).str.split(",").apply(
            lambda items: [item.strip() for item in items]
        )
        for label in labels:
            features[label] = selections.apply(lambda s: int(label in s))
    colours = df[TEXT_COLS[1]].fillna("").astype(str).str.lower()
    for colour in COLOURS:
        features["colour_" + colour] = colours.str.contains(
            r"\b" + colour + r"\b", regex=True
        ).astype(int)
    for colour, pattern in [
        ("blue", r"\bnavy\b"), ("gray", r"\bgrey\b"),
        ("gold", r"\bgolden\b"), ("yellow", r"\byellowish\b"),
    ]:
        features["colour_" + colour] = (
            features["colour_" + colour]
            | colours.str.contains(pattern).astype(int)
        )
    features["payment"] = df[TEXT_COLS[-1]].apply(_parse_payment)
    features["missing_song"] = df[TEXT_COLS[2]].isna().astype(int)
    return features


def _tfidf_matrix(series, vocabulary, idf):
    """Compute TF-IDF using the fitted vocabulary, IDF weights, and L2 normalization."""
    n_rows = len(series)
    arr = np.zeros((n_rows, len(idf)), dtype=np.float64)
    for row_num, text in enumerate(series.fillna("")):
        for token in _TOKEN_RE.findall(str(text).lower()):
            token_index = vocabulary.get(token)
            if token_index is not None:
                arr[row_num, token_index] += 1.0
    arr *= np.asarray(idf, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=1)
    norm[norm == 0] = 1.0
    arr /= norm[:, None]
    return arr


def _transform(df, state):
    clean = df.copy().replace(_MISSING_RE, np.nan, regex=True)
    features = _basic_features(clean)
    for field in state["tfidf"]:
        col = field["source_column"]
        values = _tfidf_matrix(clean[col], field["vocabulary"], field["idf"])
        names = [col + "_" + word for word in field["terms"]]
        part = pd.DataFrame(values, index=clean.index, columns=names)
        features = pd.concat([features, part], axis=1)
    features = features.reindex(columns=state["feature_columns"])
    for col in NUMERIC_COLS:
        features[col] = features[col].fillna(state["train_medians"][col])
    x = features.to_numpy(dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite input features after preprocessing.")
    return x


def _forest_predict(x, model):
    """Aggregate class probabilities from each decision tree in the forest."""
    x = x.astype(np.float32, copy=False)  # Use float32 values for decision-tree threshold comparisons.
    n = x.shape[0]
    n_trees = len(model["offsets"]) - 1
    classes = model["classes"].astype(str)
    probs = np.zeros((n, len(classes)), dtype=np.float64)
    left = model["children_left"]
    right = model["children_right"]
    feat = model["feature"]
    thresholds = model["threshold"]
    values = model["class_probs"]
    offsets = model["offsets"]

    for tree in range(n_trees):
        base = int(offsets[tree])
        current = np.full(n, base, dtype=np.int32)
        # Every tree is acyclic; finish traversal when all rows reach leaves.
        while True:
            features_at_nodes = feat[current]
            active = features_at_nodes >= 0
            if not np.any(active):
                break
            active_rows = np.where(active)[0]
            nodes = current[active_rows]
            split_col = feat[nodes]
            goes_left = x[active_rows, split_col] <= thresholds[nodes]
            current[active_rows] = np.where(goes_left, left[nodes], right[nodes])
        probs += values[current]

    # Multiplying probabilities by 1/n_trees doesn't change argmax.
    return classes[np.argmax(probs, axis=1)].tolist()


def predict_all(filename):
    """Return one sport label per CSV row, preserving the input row order."""
    df = pd.read_csv(filename)
    if len(df) == 0:
        return []
    state = json.loads(zlib.decompress(base64.b85decode("".join(_EMBEDDED_PREPROCESSOR))))
    with np.load(io.BytesIO(base64.b85decode("".join(_EMBEDDED_RF))), allow_pickle=False) as loaded:
        model = {name: loaded[name] for name in loaded.files}
    x = _transform(df, state)
    if x.shape[1] != len(state["feature_columns"]):
        raise ValueError("Incorrect feature dimension.")
    return _forest_predict(x, model)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Predict sport labels for every row in an input CSV file."
    )
    parser.add_argument("filename", help="path to the input CSV file")
    arguments = parser.parse_args()
    print(predict_all(arguments.filename)[:10])
