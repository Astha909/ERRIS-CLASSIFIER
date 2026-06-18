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


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        embedding_dim=128,
        num_heads=4
    ):
        super().__init__()

        assert (
            embedding_dim % num_heads == 0
        )

        self.embedding_dim = embedding_dim

        self.num_heads = num_heads

        self.head_dim = (
            embedding_dim // num_heads
        )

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

        self.output_linear = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.softmax = nn.Softmax(dim=-1)

    def split_heads(self, x):
        batch_size, seq_len, emb_dim = x.shape

        x = x.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim
        )

        x = x.transpose(1, 2)

        return x

    def combine_heads(self, x):
        batch_size, num_heads, seq_len, head_dim = x.shape

        x = x.transpose(1, 2)

        x = x.contiguous().view(
            batch_size,
            seq_len,
            self.embedding_dim
        )

        return x

    def forward(
        self,
        embeddings,
        attention_mask=None
    ):
        Q = self.query(embeddings)

        K = self.key(embeddings)

        V = self.value(embeddings)

        Q = self.split_heads(Q)

        K = self.split_heads(K)

        V = self.split_heads(V)

        scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        )

        scores = scores / math.sqrt(
            self.head_dim
        )

        if attention_mask is not None:
            mask = (
                attention_mask
                .unsqueeze(1)
                .unsqueeze(2)
            )

            scores = scores.masked_fill(
                mask == 0,
                -1e9
            )

        attention_weights = self.softmax(scores)

        attention_output = torch.matmul(
            attention_weights,
            V
        )

        attention_output = self.combine_heads(
            attention_output
        )

        output = self.output_linear(
            attention_output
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

    attention = MultiHeadAttention(
        embedding_dim=128,
        num_heads=4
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

    print(
        "Number of Heads:",
        attention.num_heads
    )

    print(
        "Head Dimension:",
        attention.head_dim
    )