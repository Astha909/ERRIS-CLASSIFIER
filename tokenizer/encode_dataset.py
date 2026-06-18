import sys
import os

sys.path.append(
    os.path.abspath(".")
)

import json
import torch
import pandas as pd

from tokenizer import SimpleTokenizer

# =========================================================
# LOAD TOKENIZER
# =========================================================

tokenizer = SimpleTokenizer()

# =========================================================
# LOAD LABEL IDS
# =========================================================

with open(
    "label_ids.json",
    "r",
    encoding="utf-8"
) as file:

    label_ids = json.load(file)

level1_ids = label_ids["level1"]

level2_ids = label_ids["level2"]

level3_ids = label_ids["level3"]

# =========================================================
# DATASET PATHS
# =========================================================

dataset_paths = {

    "train":
    "dataset/splits/train.csv",

    "validation":
    "dataset/splits/validation.csv",

    "test":
    "dataset/splits/test.csv"
}

# =========================================================
# CREATE OUTPUT DIRECTORY
# =========================================================

os.makedirs(
    "dataset/encoded",
    exist_ok=True
)

# =========================================================
# ENCODE DATASETS
# =========================================================

for split_name, dataset_path in dataset_paths.items():

    print(f"\nEncoding: {split_name}\n")

    df = pd.read_csv(dataset_path)

    input_ids = []

    attention_masks = []

    level1_labels = []

    level2_labels = []

    level3_labels = []

    skipped_samples = 0

    # =====================================================
    # PROCESS EACH SAMPLE
    # =====================================================

    for _, row in df.iterrows():

        text = str(
            row["text"]
        )

        level1 = str(
            row["level1"]
        ).strip().lower()

        level2 = str(
            row["level2"]
        ).strip().lower()

        level3 = str(
            row["level3"]
        ).strip().lower()

        # =================================================
        # INVALID LABEL CHECK
        # =================================================

        if level1 not in level1_ids:
            skipped_samples += 1
            continue

        if level2 not in level2_ids:
            skipped_samples += 1
            continue

        if level3 not in level3_ids:
            skipped_samples += 1
            continue

        # =================================================
        # TOKENIZE
        # =================================================

        encoded = tokenizer.encode(
            text
        )

        input_ids.append(
            encoded["token_ids"]
        )

        attention_masks.append(
            encoded["attention_mask"]
        )

        level1_labels.append(
            level1_ids[level1]
        )

        level2_labels.append(
            level2_ids[level2]
        )

        level3_labels.append(
            level3_ids[level3]
        )

    # =====================================================
    # CONVERT TO TENSORS
    # =====================================================

    encoded_dataset = {

        "input_ids": torch.tensor(
            input_ids,
            dtype=torch.long
        ),

        "attention_mask": torch.tensor(
            attention_masks,
            dtype=torch.long
        ),

        "level1_labels": torch.tensor(
            level1_labels,
            dtype=torch.long
        ),

        "level2_labels": torch.tensor(
            level2_labels,
            dtype=torch.long
        ),

        "level3_labels": torch.tensor(
            level3_labels,
            dtype=torch.long
        )
    }

    # =====================================================
    # SAVE ENCODED DATASET
    # =====================================================

    output_path = (
        f"dataset/encoded/encoded_{split_name}.pt"
    )

    torch.save(
        encoded_dataset,
        output_path
    )

    # =====================================================
    # INFO
    # =====================================================

    print(
        f"\nSaved: {output_path}"
    )

    print(
        "Input Shape:",
        encoded_dataset["input_ids"].shape
    )

    print(
        "Skipped Samples:",
        skipped_samples
    )

# =========================================================
# FINAL INFO
# =========================================================

print(
    "\nEncoding Completed Successfully.\n"
)