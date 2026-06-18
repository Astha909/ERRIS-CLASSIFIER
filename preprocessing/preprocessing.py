import pandas as pd
from pathlib import Path

# =========================================================
# PATHS
# =========================================================

RAW_DATASET_DIR = Path("dataset/raw")

OUTPUT_FILE = RAW_DATASET_DIR / "merged_dataset.csv"

# =========================================================
# CSV DATASETS
# =========================================================

csv_files = [
    "goemotions_1.csv",
    "goemotions_2.csv",
    "goemotions_3.csv",
    "Social_Media_Sentiment_Analysis_AI_Trends_2026.csv",
]

# =========================================================
# LOAD CSV FILES
# =========================================================

dataframes = []

for file_name in csv_files:

    file_path = RAW_DATASET_DIR / file_name

    print(f"Loading CSV: {file_name}")

    df = pd.read_csv(file_path)

    dataframes.append(df)

# =========================================================
# LOAD PARQUET FILE
# =========================================================

parquet_file = RAW_DATASET_DIR / "train-.parquet"

print(f"Loading Parquet: {parquet_file.name}")

df = pd.read_parquet(parquet_file)

dataframes.append(df)

# =========================================================
# MERGE DATASETS
# =========================================================

merged_df = pd.concat(
    dataframes,
    ignore_index=True
)

# =========================================================
# SAVE MERGED DATASET
# =========================================================

merged_df.to_csv(
    OUTPUT_FILE,
    index=False
)

# =========================================================
# INFO
# =========================================================

print("\nMerged dataset created successfully.")

print(f"Output File: {OUTPUT_FILE}")

print(f"Total Rows: {len(merged_df)}")

print(f"Total Columns: {len(merged_df.columns)}")


# =========================================================
# DATASET INSPECTION
# =========================================================

print("\n================ DATASET INFO ================\n")

print("Columns:\n")
print(merged_df.columns)

print("\n=============================================\n")

print("First 5 Rows:\n")
print(merged_df.head())

print("\n=============================================\n")

print("Null Values:\n")
print(merged_df.isnull().sum())

print("\n=============================================\n")

print("Dataset Shape:\n")
print(merged_df.shape)

# =========================================================
# CREATE UNIFIED TEXT COLUMN
# =========================================================

merged_df["text"] = merged_df["text"].fillna(
    merged_df["post_text"]
)

# =========================================================
# KEEP ONLY REQUIRED COLUMNS
# =========================================================

required_columns = [
    "text",

    # GOEMOTIONS LABELS
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",

    # SOCIAL DATASET LABELS
    "emotion_label",
    "sentiment_label"
]

filtered_df = merged_df[required_columns]

# =========================================================
# SAVE FILTERED DATASET
# =========================================================

FILTERED_OUTPUT = Path(
    "dataset/processed/filtered_dataset.csv"
)

filtered_df.to_csv(
    FILTERED_OUTPUT,
    index=False
)

# =========================================================
# FILTERED DATASET INFO
# =========================================================

print("\n================ FILTERED DATASET ================\n")

print(filtered_df.head())

print("\n==================================================\n")

print(filtered_df.columns)

print("\n==================================================\n")

print(filtered_df.shape)

# =========================================================
# REMOVE INVALID TEXT ROWS
# =========================================================

cleaned_df = filtered_df.copy()

# REMOVE NULL TEXT
cleaned_df = cleaned_df.dropna(
    subset=["text"]
)

# CONVERT TO STRING
cleaned_df["text"] = cleaned_df["text"].astype(str)

# REMOVE EMPTY TEXT
cleaned_df = cleaned_df[
    cleaned_df["text"].str.strip() != ""
]

# =========================================================
# SAVE CLEANED DATASET
# =========================================================

CLEANED_OUTPUT = Path(
    "dataset/processed/cleaned_dataset.csv"
)

cleaned_df.to_csv(
    CLEANED_OUTPUT,
    index=False
)

# =========================================================
# CLEANED DATASET INFO
# =========================================================

print("\n================ CLEANED DATASET ================\n")

print(cleaned_df.head())

print("\n=================================================\n")

print(cleaned_df.shape)

# =========================================================
# TEXT NORMALIZATION
# =========================================================

normalized_df = cleaned_df.copy()

# LOWERCASE
normalized_df["text"] = normalized_df["text"].str.lower()

# REMOVE LINE BREAKS
normalized_df["text"] = normalized_df["text"].str.replace(
    "\n",
    " ",
    regex=False
)

# REMOVE EXTRA SPACES
normalized_df["text"] = normalized_df["text"].str.replace(
    r"\s+",
    " ",
    regex=True
)

# STRIP START/END SPACES
normalized_df["text"] = normalized_df["text"].str.strip()

# =========================================================
# SAVE NORMALIZED DATASET
# =========================================================

NORMALIZED_OUTPUT = Path(
    "dataset/processed/normalized_dataset.csv"
)

normalized_df.to_csv(
    NORMALIZED_OUTPUT,
    index=False
)

# =========================================================
# NORMALIZED DATASET INFO
# =========================================================

print("\n=============== NORMALIZED DATASET ===============\n")

print(normalized_df.head())

print("\n==================================================\n")

print(normalized_df.shape)

# =========================================================
# REMOVE DUPLICATES
# =========================================================

deduplicated_df = normalized_df.copy()

# REMOVE DUPLICATE TEXTS
deduplicated_df = deduplicated_df.drop_duplicates(
    subset=["text"]
)

# RESET INDEX
deduplicated_df = deduplicated_df.reset_index(
    drop=True
)

# =========================================================
# SAVE DEDUPLICATED DATASET
# =========================================================

DEDUPLICATED_OUTPUT = Path(
    "dataset/processed/deduplicated_dataset.csv"
)

deduplicated_df.to_csv(
    DEDUPLICATED_OUTPUT,
    index=False
)

# =========================================================
# DEDUPLICATED DATASET INFO
# =========================================================

print("\n============== DEDUPLICATED DATASET ==============\n")

print(deduplicated_df.head())

print("\n==================================================\n")

print(deduplicated_df.shape)

# =========================================================
# UNIQUE LABEL INSPECTION
# =========================================================

print("\n=============== EMOTION LABELS ===============\n")

if "emotion_label" in deduplicated_df.columns:

    print(
        deduplicated_df["emotion_label"]
        .dropna()
        .unique()
    )

print("\n=============== SENTIMENT LABELS ===============\n")

if "sentiment_label" in deduplicated_df.columns:

    print(
        deduplicated_df["sentiment_label"]
        .dropna()
        .unique()
    )

print("\n=============== GOEMOTIONS LABELS ===============\n")

goemotion_columns = [
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral"
]

active_labels = []

for column in goemotion_columns:

    if deduplicated_df[column].sum() > 0:

        active_labels.append(column)

print(active_labels)


# =========================================================
# LOAD HIERARCHY
# =========================================================

import json

with open("emotion_hierarchy.json", "r") as file:

    emotion_hierarchy = json.load(file)

# =========================================================
# CREATE HIERARCHY MAPPING
# =========================================================

goemotion_mapping = {}

for level1, level2_data in emotion_hierarchy["level1"].items():

    for level2, level3_list in level2_data.items():

        for level3 in level3_list:

            goemotion_mapping[level3] = {
                "level1": level1,
                "level2": level2,
                "level3": level3
            }

# =========================================================
# GOEMOTION -> HIERARCHY APPROXIMATION
# =========================================================

goemotion_to_hierarchy = {

    "admiration": {
        "level1": "happy",
        "level2": "accepted",
        "level3": "valued"
    },

    "amusement": {
        "level1": "happy",
        "level2": "playful",
        "level3": "joyful"
    },

    "anger": {
        "level1": "angry",
        "level2": "mad",
        "level3": "furious"
    },

    "annoyance": {
        "level1": "angry",
        "level2": "frustrated",
        "level3": "annoyed"
    },

    "approval": {
        "level1": "happy",
        "level2": "accepted",
        "level3": "respected"
    },

    "caring": {
        "level1": "happy",
        "level2": "peaceful",
        "level3": "loving"
    },

    "confusion": {
        "level1": "surprised",
        "level2": "confused",
        "level3": "perplexed"
    },

    "curiosity": {
        "level1": "happy",
        "level2": "interested",
        "level3": "curious"
    },

    "desire": {
        "level1": "happy",
        "level2": "optimistic",
        "level3": "hopeful"
    },

    "disappointment": {
        "level1": "sad",
        "level2": "hurt",
        "level3": "feeling_disappointed"
    },

    "disapproval": {
        "level1": "disgusted",
        "level2": "disapproving",
        "level3": "judgmental"
    },

    "disgust": {
        "level1": "disgusted",
        "level2": "awful",
        "level3": "revolted"
    },

    "embarrassment": {
        "level1": "sad",
        "level2": "hurt",
        "level3": "embarrassed"
    },

    "excitement": {
        "level1": "surprised",
        "level2": "excited",
        "level3": "energetic"
    },

    "fear": {
        "level1": "fearful",
        "level2": "anxious",
        "level3": "worried"
    },

    "gratitude": {
        "level1": "happy",
        "level2": "peaceful",
        "level3": "thankful"
    },

    "grief": {
        "level1": "sad",
        "level2": "despair",
        "level3": "grief"
    },

    "joy": {
        "level1": "happy",
        "level2": "content",
        "level3": "joyful"
    },

    "love": {
        "level1": "happy",
        "level2": "peaceful",
        "level3": "loving"
    },

    "nervousness": {
        "level1": "fearful",
        "level2": "threatened",
        "level3": "nervous"
    },

    "optimism": {
        "level1": "happy",
        "level2": "optimistic",
        "level3": "hopeful"
    },

    "pride": {
        "level1": "happy",
        "level2": "proud",
        "level3": "confident"
    },

    "realization": {
        "level1": "surprised",
        "level2": "amazed",
        "level3": "astonished"
    },

    "relief": {
        "level1": "happy",
        "level2": "peaceful",
        "level3": "free"
    },

    "remorse": {
        "level1": "sad",
        "level2": "guilty",
        "level3": "remorseful"
    },

    "sadness": {
        "level1": "sad",
        "level2": "despair",
        "level3": "grief"
    },

    "surprise": {
        "level1": "surprised",
        "level2": "startled",
        "level3": "shocked"
    },

    "neutral": {
        "level1": "bad",
        "level2": "bored",
        "level3": "indifferent"
    }
}

# =========================================================
# CREATE HIERARCHICAL DATASET
# =========================================================

hierarchical_rows = []

for _, row in deduplicated_df.iterrows():

    mapped = False

    # =====================================================
    # GOEMOTIONS MAPPING
    # =====================================================

    for emotion in goemotion_columns:

        if emotion in row and row[emotion] == 1:

            if emotion in goemotion_to_hierarchy:

                hierarchy = goemotion_to_hierarchy[emotion]

                hierarchical_rows.append({

                    "text": row["text"],

                    "level1": hierarchy["level1"],

                    "level2": hierarchy["level2"],

                    "level3": hierarchy["level3"]
                })

                mapped = True

    # =====================================================
    # SOCIAL DATASET FALLBACK
    # =====================================================

    if not mapped:

        emotion_label = str(
            row.get("emotion_label", "")
        ).lower()

        if emotion_label == "sad":

            hierarchical_rows.append({

                "text": row["text"],

                "level1": "sad",

                "level2": "despair",

                "level3": "grief"
            })

        elif emotion_label == "angry":

            hierarchical_rows.append({

                "text": row["text"],

                "level1": "angry",

                "level2": "mad",

                "level3": "furious"
            })

        elif emotion_label == "fear":

            hierarchical_rows.append({

                "text": row["text"],

                "level1": "fearful",

                "level2": "anxious",

                "level3": "worried"
            })

        elif emotion_label == "neutral":

            hierarchical_rows.append({

                "text": row["text"],

                "level1": "bad",

                "level2": "bored",

                "level3": "indifferent"
            })

# =========================================================
# CREATE FINAL DATAFRAME
# =========================================================

hierarchical_df = pd.DataFrame(
    hierarchical_rows
)

# =========================================================
# SAVE HIERARCHICAL DATASET
# =========================================================

HIERARCHICAL_OUTPUT = Path(
    "dataset/mapped/hierarchical_dataset.csv"
)

hierarchical_df.to_csv(
    HIERARCHICAL_OUTPUT,
    index=False
)

# =========================================================
# HIERARCHICAL DATASET INFO
# =========================================================

print("\n=========== HIERARCHICAL DATASET ===========\n")

print(hierarchical_df.head())

print("\n============================================\n")

print(hierarchical_df.shape)


# =========================================================
# CREATE LEVEL-WISE DATASETS
# =========================================================

level1_df = hierarchical_df[
    ["text", "level1"]
]

level2_df = hierarchical_df[
    ["text", "level2"]
]

level3_df = hierarchical_df[
    ["text", "level3"]
]

# =========================================================
# SAVE LEVEL 1 DATASET
# =========================================================

level1_df.to_csv(
    "dataset/mapped/level1_mapped.csv",
    index=False
)

# =========================================================
# SAVE LEVEL 2 DATASET
# =========================================================

level2_df.to_csv(
    "dataset/mapped/level2_mapped.csv",
    index=False
)

# =========================================================
# SAVE LEVEL 3 DATASET
# =========================================================

level3_df.to_csv(
    "dataset/mapped/level3_mapped.csv",
    index=False
)

# =========================================================
# INFO
# =========================================================

print("\n=========== LEVEL DATASETS CREATED ===========\n")

print(level1_df.shape)
print(level2_df.shape)
print(level3_df.shape)

# =========================================================
# TRAIN / VALIDATION / TEST SPLIT
# =========================================================

from sklearn.model_selection import train_test_split

# =========================================================
# LOAD HIERARCHICAL DATASET
# =========================================================

split_df = hierarchical_df.copy()

# =========================================================
# TRAIN + TEMP SPLIT
# =========================================================

train_df, temp_df = train_test_split(
    split_df,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

# =========================================================
# VALIDATION + TEST SPLIT
# =========================================================

validation_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42,
    shuffle=True
)

# =========================================================
# SAVE TRAIN DATASET
# =========================================================

train_df.to_csv(
    "dataset/splits/train.csv",
    index=False
)

# =========================================================
# SAVE VALIDATION DATASET
# =========================================================

validation_df.to_csv(
    "dataset/splits/validation.csv",
    index=False
)

# =========================================================
# SAVE TEST DATASET
# =========================================================

test_df.to_csv(
    "dataset/splits/test.csv",
    index=False
)

# =========================================================
# SPLIT INFO
# =========================================================

print("\n================ DATASET SPLITS ================\n")

print(f"Train Shape: {train_df.shape}")

print(f"Validation Shape: {validation_df.shape}")

print(f"Test Shape: {test_df.shape}")

print("\n================================================\n")