import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SingleHeadSelfAttention(nn.Module):
    def __init__(self, config):
        """
        Initializes separate linear layers for Q, K, V and a causal mask.
        """
        super().__init__()
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

        # Register a lower-triangular mask as a buffer (not a trainable parameter)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size))
        )

    def forward(self, x):
        """
        Defines the data flow through the module.
        Input x shape: (B, T, C)
        """
        B, T, C = x.size()

        # 1. Project x into Q, K, and V separately
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Calculate attention scores
        # (B, T, C) @ (B, C, T) -> (B, T, T)
        scaled_scores = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))

        # 3. Apply the causal mask: fill future positions (where mask == 0) with -inf
        scaled_scores = scaled_scores.masked_fill(self.bias[:T, :T] == 0, float("-inf"))

        # 4. Softmax turns -inf into 0, preventing attention to future tokens
        attention_weights = F.softmax(scaled_scores, dim=-1)

        # 5. Aggregate values
        # (B, T, T) @ (B, T, C) -> (B, T, C)
        output = attention_weights @ v

        return output