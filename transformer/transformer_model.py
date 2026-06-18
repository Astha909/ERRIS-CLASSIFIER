import sys
import os

sys.path.append(
    os.path.abspath(".")
)

import torch
import torch.nn as nn

from transformer.encoder_block import EncoderBlock
from embeddings.embedding import TokenEmbedding
from tokenizer.tokenizer import SimpleTokenizer


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        num_heads=4,
        ff_dim=512,
        num_layers=2,
        max_length=64,
        dropout=0.1
    ):
        super().__init__()

        self.embedding = TokenEmbedding(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            max_length=max_length
        )

        self.encoder_layers = nn.ModuleList(
            [
                EncoderBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    ff_dim=ff_dim,
                    dropout=dropout
                )

                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        input_ids,
        attention_mask=None
    ):
        x = self.embedding(input_ids)

        for layer in self.encoder_layers:
            x = layer(
                x,
                attention_mask
            )

        cls_vector = x[:, 0]

        return x, cls_vector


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

    model = TransformerEncoder(
        vocab_size=vocab_size,
        embedding_dim=128,
        num_heads=4,
        ff_dim=512,
        num_layers=2,
        max_length=64
    )

    sequence_output, cls_vector = model(
        input_ids,
        attention_mask
    )

    print(
        "Sequence Output Shape:",
        sequence_output.shape
    )

    print(
        "CLS Vector Shape:",
        cls_vector.shape
    )