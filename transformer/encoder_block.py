import sys
import os

sys.path.append(
    os.path.abspath(".")
)

import torch
import torch.nn as nn

from attention.multihead_attention import MultiHeadAttention
from embeddings.embedding import TokenEmbedding
from tokenizer.tokenizer import SimpleTokenizer


# =========================================================
# FEED FORWARD NETWORK
# =========================================================

class FeedForward(nn.Module):

    def __init__(
        self,
        embedding_dim=128,
        ff_dim=512,
        dropout=0.1
    ):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                embedding_dim,
                ff_dim
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(
                ff_dim,
                embedding_dim
            )
        )

    def forward(self, x):

        return self.network(x)


# =========================================================
# TRANSFORMER ENCODER BLOCK
# =========================================================

class EncoderBlock(nn.Module):

    def __init__(
        self,
        embedding_dim=128,
        num_heads=4,
        ff_dim=512,
        dropout=0.1
    ):
        super().__init__()

        # =============================================
        # MULTI HEAD ATTENTION
        # =============================================

        self.attention = MultiHeadAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads
        )

        # =============================================
        # LAYER NORMALIZATION
        # =============================================

        self.norm1 = nn.LayerNorm(
            embedding_dim
        )

        self.norm2 = nn.LayerNorm(
            embedding_dim
        )

        # =============================================
        # FEED FORWARD NETWORK
        # =============================================

        self.feed_forward = FeedForward(
            embedding_dim=embedding_dim,
            ff_dim=ff_dim,
            dropout=dropout
        )

        # =============================================
        # DROPOUT
        # =============================================

        self.dropout = nn.Dropout(
            dropout
        )

    # =====================================================
    # FORWARD PASS
    # =====================================================

    def forward(
        self,
        embeddings,
        attention_mask=None
    ):

        # =================================================
        # MULTI HEAD ATTENTION
        # =================================================

        attention_output = self.attention(
            embeddings,
            attention_mask
        )

        # =================================================
        # RESIDUAL CONNECTION + LAYERNORM
        # =================================================

        x = self.norm1(

            embeddings +

            self.dropout(
                attention_output
            )
        )

        # =================================================
        # FEED FORWARD
        # =================================================

        ff_output = self.feed_forward(x)

        # =================================================
        # SECOND RESIDUAL + LAYERNORM
        # =================================================

        output = self.norm2(

            x +

            self.dropout(
                ff_output
            )
        )

        return output


# =========================================================
# TESTING
# =========================================================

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

    attention_mask = torch.tensor(

        [encoded["attention_mask"]],

        dtype=torch.long
    )

    vocab_size = len(
        tokenizer.vocab
    )

    # =====================================================
    # TOKEN EMBEDDINGS
    # =====================================================

    embedding_layer = TokenEmbedding(

        vocab_size=vocab_size,

        embedding_dim=128,

        max_length=64
    )

    embeddings = embedding_layer(
        input_ids
    )

    # =====================================================
    # ENCODER BLOCK
    # =====================================================

    encoder = EncoderBlock(

        embedding_dim=128,

        num_heads=4,

        ff_dim=512,

        dropout=0.1
    )

    output = encoder(

        embeddings,

        attention_mask
    )

    # =====================================================
    # OUTPUT INFO
    # =====================================================

    print(
        "\nInput Embedding Shape:"
    )

    print(
        embeddings.shape
    )

    print(
        "\nEncoder Output Shape:"
    )

    print(
        output.shape
    )