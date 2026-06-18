import sys
import os

sys.path.append(
    os.path.abspath(".")
)

import torch

from classifier.classifier_heads import (
    HierarchicalClassifier
)

from tokenizer.tokenizer import SimpleTokenizer


def decode_predictions(logits):
    probabilities = torch.softmax(
        logits,
        dim=-1
    )

    predictions = torch.argmax(
        probabilities,
        dim=-1
    )

    confidence = torch.max(
        probabilities,
        dim=-1
    ).values

    return predictions, confidence


if __name__ == "__main__":
    tokenizer = SimpleTokenizer()

    sample_text = "i feel lonely and abandoned"

    encoded = tokenizer.encode(
        sample_text
    )

    input_ids = torch.tensor(
        [encoded["token_ids"]],
        dtype=torch.long
    )

    attention_mask = torch.tensor(
        [encoded["attention_mask"]],
        dtype=torch.long
    )

    vocab_size = len(tokenizer.vocab)

    model = HierarchicalClassifier(
        vocab_size=vocab_size
    )

    model.eval()

    with torch.no_grad():
        outputs = model(
            input_ids,
            attention_mask
        )

    level1_pred, level1_conf = (
        decode_predictions(
            outputs["level1_logits"]
        )
    )

    level2_pred, level2_conf = (
        decode_predictions(
            outputs["level2_logits"]
        )
    )

    level3_pred, level3_conf = (
        decode_predictions(
            outputs["level3_logits"]
        )
    )

    print(
        "Level1 Prediction:",
        level1_pred.item()
    )

    print(
        "Level1 Confidence:",
        level1_conf.item()
    )

    print(
        "Level2 Prediction:",
        level2_pred.item()
    )

    print(
        "Level2 Confidence:",
        level2_conf.item()
    )

    print(
        "Level3 Prediction:",
        level3_pred.item()
    )

    print(
        "Level3 Confidence:",
        level3_conf.item()
    )

    print(
        "Evaluation Completed"
    )