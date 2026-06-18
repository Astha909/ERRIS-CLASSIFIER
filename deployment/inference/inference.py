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


class EmotionInference:
    def __init__(self):
        self.tokenizer = SimpleTokenizer()

        vocab_size = len(
            self.tokenizer.vocab
        )

        self.model = HierarchicalClassifier(
            vocab_size=vocab_size
        )

        self.model.eval()

    def decode_predictions(self, logits):
        probabilities = torch.softmax(
            logits,
            dim=-1
        )

        prediction = torch.argmax(
            probabilities,
            dim=-1
        )

        confidence = torch.max(
            probabilities,
            dim=-1
        ).values

        return (
            prediction.item(),
            confidence.item()
        )

    def predict(self, text):
        encoded = self.tokenizer.encode(
            text
        )

        input_ids = torch.tensor(
            [encoded["token_ids"]],
            dtype=torch.long
        )

        attention_mask = torch.tensor(
            [encoded["attention_mask"]],
            dtype=torch.long
        )

        with torch.no_grad():
            outputs = self.model(
                input_ids,
                attention_mask
            )

        level1 = self.decode_predictions(
            outputs["level1_logits"]
        )

        level2 = self.decode_predictions(
            outputs["level2_logits"]
        )

        level3 = self.decode_predictions(
            outputs["level3_logits"]
        )

        return {
            "input_text": text,

            "level1_prediction": {
                "class_id": level1[0],
                "confidence": level1[1]
            },

            "level2_prediction": {
                "class_id": level2[0],
                "confidence": level2[1]
            },

            "level3_prediction": {
                "class_id": level3[0],
                "confidence": level3[1]
            }
        }


if __name__ == "__main__":
    engine = EmotionInference()

    result = engine.predict(
        "i feel lonely and abandoned"
    )

    print(result)