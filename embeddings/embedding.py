import json
import torch
import torch.nn as nn

import sys
import os

sys.path.append(
    os.path.abspath(".")
)

from tokenizer.tokenizer import SimpleTokenizer


class TokenEmbedding(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        max_length=64
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.position_embedding = nn.Embedding(
            max_length,
            embedding_dim
        )

        self.max_length = max_length
        self.embedding_dim = embedding_dim

    def forward(
        self,
        input_ids
    ):
        batch_size, seq_length = input_ids.shape

        positions = torch.arange(
            0,
            seq_length,
            device=input_ids.device
        ).unsqueeze(0).expand(
            batch_size,
            seq_length
        )

        token_vectors = self.token_embedding(
            input_ids
        )

        position_vectors = self.position_embedding(
            positions
        )

        embeddings = (
            token_vectors +
            position_vectors
        )

        return embeddings


if __name__ == "__main__":

    tokenizer = SimpleTokenizer()

    sample_text = (
        "i feel lonely and abandoned"
    )

    encoded = tokenizer.encode(
        sample_text
    )

    input_ids = torch.tensor(
        [encoded["token_ids"]],
        dtype=torch.long
    )

    with open(
        "tokenizer/vocab/vocab.json",
        "r",
        encoding="utf-8"
    ) as f:

        vocab = json.load(f)

    model = TokenEmbedding(
        vocab_size=len(vocab),
        embedding_dim=128,
        max_length=64
    )

    output = model(
        input_ids
    )

    print(
        "Input Shape:",
        input_ids.shape
    )

    print(
        "Embedding Shape:",
        output.shape
    )
