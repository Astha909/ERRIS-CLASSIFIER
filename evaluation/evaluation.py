import sys
import os

ROOT_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.append(ROOT_PATH)

import torch

from classifier.classifier_heads import (
    HierarchicalClassifier
)

from tokenizer.tokenizer import (
    SimpleTokenizer
)

# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Using Device:",
    device
)

# =========================================================
# LOAD TOKENIZER
# =========================================================

tokenizer = SimpleTokenizer()

vocab_size = len(
    tokenizer.vocab
)

# =========================================================
# LOAD TEST DATA
# =========================================================

test_data = torch.load(
    "dataset/encoded/encoded_test.pt"
)

# =========================================================
# LOAD MODEL
# =========================================================

model = HierarchicalClassifier(
    vocab_size=vocab_size
).to(device)

model.load_state_dict(
    torch.load(
        "checkpoints/best_model.pth",
        map_location=device
    )
)

model.eval()

# =========================================================
# MOVE TEST DATA TO DEVICE
# =========================================================

input_ids = test_data[
    "input_ids"
].to(device)

attention_mask = test_data[
    "attention_mask"
].to(device)

level1_labels = test_data[
    "level1_labels"
].to(device)

level2_labels = test_data[
    "level2_labels"
].to(device)

level3_labels = test_data[
    "level3_labels"
].to(device)

# =========================================================
# EVALUATION
# =========================================================

with torch.no_grad():

    outputs = model(
        input_ids,
        attention_mask
    )

# =========================================================
# PREDICTIONS
# =========================================================

level1_predictions = torch.argmax(
    outputs["level1_logits"],
    dim=1
)

level2_predictions = torch.argmax(
    outputs["level2_logits"],
    dim=1
)

level3_predictions = torch.argmax(
    outputs["level3_logits"],
    dim=1
)

# =========================================================
# ACCURACY
# =========================================================

level1_accuracy = (
    (
        level1_predictions ==
        level1_labels
    ).float().mean()
) * 100

level2_accuracy = (
    (
        level2_predictions ==
        level2_labels
    ).float().mean()
) * 100

level3_accuracy = (
    (
        level3_predictions ==
        level3_labels
    ).float().mean()
) * 100

print()

print(
    "Level1 Accuracy:",
    level1_accuracy.item()
)

print(
    "Level2 Accuracy:",
    level2_accuracy.item()
)

print(
    "Level3 Accuracy:",
    level3_accuracy.item()
)

print()

print(
    "Evaluation Completed"
)
