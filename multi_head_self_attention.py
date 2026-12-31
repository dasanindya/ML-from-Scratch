import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config):
        """
        Initializes separate linear layers for Q, K, V, an output projection,
        and a causal mask for multi-head self-attention.
        """
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # Separate projections for Q, K, and V
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

        # Output projection to combine the concatenated heads
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

        # Causal mask buffer shaped for broadcasting across (B, n_head, T, T)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
        )

    def forward(self, x):
        """
        Defines the data flow through the module.
        Input x shape: (B, T, C)
        """
        B, T, C = x.size()

        # 1. Project x into Q, K, and V separately
        # Each shape: (B, T, C)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Split C into (n_head, head_dim) and transpose to put n_head before T
        # (B, T, C) -> (B, T, n_head, head_dim) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # 3. Calculate scaled dot-product attention scores per head
        # (B, nh, T, hs) @ (B, nh, hs, T) -> (B, nh, T, T)
        scaled_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 4. Apply causal mask
        scaled_scores = scaled_scores.masked_fill(
            self.bias[:, :, :T, :T] == 0, float("-inf")
        )

        # 5. Softmax over the last dimension
        attention_weights = F.softmax(scaled_scores, dim=-1)

        # 6. Aggregate values per head
        # (B, nh, T, T) @ (B, nh, T, hs) -> (B, nh, T, hs)
        output = attention_weights @ v

        # 7. Re-assemble all head outputs side by side
        # (B, nh, T, hs) -> (B, T, nh, hs) -> (B, T, C)
        output = output.transpose(1, 2).contiguous().view(B, T, C)

        # 8. Final linear projection
        output = self.c_proj(output)

        return output