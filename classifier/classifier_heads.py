import sys
import os

sys.path.append(
    os.path.abspath(".")
)

import torch
import torch.nn as nn

from tokenizer.tokenizer import SimpleTokenizer
from transformer.transformer_model import TransformerEncoder


class HierarchicalClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=256,
        num_heads=8,
        ff_dim=1024,
        num_layers=4,
        max_length=64,
        dropout=0.2
    ):
        super().__init__()

        self.transformer = TransformerEncoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            ff_dim=ff_dim,
            num_layers=num_layers,
            max_length=max_length,
            dropout=dropout
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.level1_head = nn.Linear(
            embedding_dim,
            7
        )

        self.level2_head = nn.Linear(
            embedding_dim,
            41
        )

        self.level3_head = nn.Linear(
            embedding_dim,
            79
        )

    def forward(
        self,
        input_ids,
        attention_mask=None
    ):
        sequence_output, cls_vector = (
            self.transformer(
                input_ids,
                attention_mask
            )
        )

        cls_vector = self.dropout(
            cls_vector
        )

        level1_logits = self.level1_head(
            cls_vector
        )

        level2_logits = self.level2_head(
            cls_vector
        )

        level3_logits = self.level3_head(
            cls_vector
        )

        return {
            "sequence_output": sequence_output,
            "cls_vector": cls_vector,
            "level1_logits": level1_logits,
            "level2_logits": level2_logits,
            "level3_logits": level3_logits
        }


if __name__ == "__main__":
    tokenizer = SimpleTokenizer()

    sample_text = "i feel lonely and abandoned"

    encoded = tokenizer.encode(sample_text)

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

    outputs = model(
        input_ids,
        attention_mask
    )

    print(
        "Level1 Shape:",
        outputs["level1_logits"].shape
    )

    print(
        "Level2 Shape:",
        outputs["level2_logits"].shape
    )

    print(
        "Level3 Shape:",
        outputs["level3_logits"].shape
    )