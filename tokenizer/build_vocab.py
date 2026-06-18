import json
import pandas as pd

from collections import Counter

# =========================================================
# CONFIG
# =========================================================

TRAIN_DATASET_PATH = "dataset/splits/train.csv"

VOCAB_OUTPUT_PATH = "tokenizer/vocab/vocab.json"

MAX_VOCAB_SIZE = 30000

SPECIAL_TOKENS = [
    "<PAD>",
    "<UNK>",
    "<CLS>"
]

# =========================================================
# LOAD TRAIN DATASET
# =========================================================

print("\nLoading Train Dataset...\n")

df = pd.read_csv(TRAIN_DATASET_PATH)

print(df.head())

# =========================================================
# TEXT CLEANING
# =========================================================

def clean_text(text):

    text = str(text).lower().strip()

    text = " ".join(text.split())

    return text

# =========================================================
# TOKENIZATION
# =========================================================

def tokenize(text):

    text = clean_text(text)

    return text.split()

# =========================================================
# BUILD TOKEN COUNTER
# =========================================================

print("\nBuilding Vocabulary Counter...\n")

counter = Counter()

for text in df["text"]:

    tokens = tokenize(text)

    counter.update(tokens)

# =========================================================
# MOST COMMON TOKENS
# =========================================================

most_common_tokens = counter.most_common(
    MAX_VOCAB_SIZE
)

# =========================================================
# CREATE VOCAB
# =========================================================

vocab = {}

# SPECIAL TOKENS FIRST

for idx, token in enumerate(SPECIAL_TOKENS):

    vocab[token] = idx

# NORMAL TOKENS

current_index = len(vocab)

for token, _ in most_common_tokens:

    if token not in vocab:

        vocab[token] = current_index

        current_index += 1

# =========================================================
# SAVE VOCAB
# =========================================================

with open(
    VOCAB_OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        vocab,
        file,
        indent=4
    )

# =========================================================
# INFO
# =========================================================

print("\nVocabulary Created Successfully.\n")

print(f"Vocabulary Size: {len(vocab)}")

print(f"Vocabulary Saved At: {VOCAB_OUTPUT_PATH}")