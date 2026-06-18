import sys
import os

sys.path.append(
    os.path.abspath(".")
)

import math

import torch
import torch.nn as nn

from embeddings.embedding import TokenEmbedding
from tokenizer.tokenizer import SimpleTokenizer


class SelfAttention(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()

        self.embedding_dim = embedding_dim

        self.query = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.key = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.value = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self,
        embeddings,
        attention_mask=None
    ):
        Q = self.query(embeddings)

        K = self.key(embeddings)

        V = self.value(embeddings)

        scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        )

        scores = scores / math.sqrt(
            self.embedding_dim
        )

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1)

            scores = scores.masked_fill(
                mask == 0,
                -1e9
            )

        attention_weights = self.softmax(scores)

        output = torch.matmul(
            attention_weights,
            V
        )

        return output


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

    embedding_layer = TokenEmbedding(
        vocab_size=vocab_size,
        embedding_dim=128,
        max_length=64
    )

    embeddings = embedding_layer(
        input_ids
    )

    attention = SelfAttention(
        embedding_dim=128
    )

    output = attention(
        embeddings,
        attention_mask
    )

    print(
        "Embedding Shape:",
        embeddings.shape
    )

    print(
        "Attention Output Shape:",
        output.shape
    )