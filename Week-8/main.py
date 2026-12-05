import torch
import math
import torch.nn as nn

def scaled_dot_product_attention(Q, K, V, causal=False):
    scores = torch.matmul(Q, K.transpose(-2, -1))
    scores = scores / math.sqrt(Q.size(-1))
    if causal:
        seq_len = Q.size(-2)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=Q.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, V), weights

Q, K, V = torch.randn(1, 3, 4), torch.randn(1, 3, 4), torch.randn(1, 3, 4)
output, weights = scaled_dot_product_attention(Q, K, V)
print("Scaled Dot-Product Attention")
print("--------------------------------")
print("Query Shape:", Q.shape)
print("Key Shape:", K.shape)
print("Value Shape:", V.shape)
print("\\nAttention Weights:\\n", weights)
print("\\nAttention Output:\\n", output)
print("\\nOutput Shape:", output.shape)

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim, self.num_heads = embed_dim, num_heads
        self.head_dim = embed_dim // num_heads
        self.W_Q = nn.Linear(embed_dim, embed_dim)
        self.W_K = nn.Linear(embed_dim, embed_dim)
        self.W_V = nn.Linear(embed_dim, embed_dim)
        self.W_O = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, causal=False):
        batch_size, seq_len, _ = x.shape
        Q, K, V = self.W_Q(x), self.W_K(x), self.W_V(x)
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        out, attn_weights = scaled_dot_product_attention(Q, K, V, causal)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        return self.W_O(out), attn_weights

print("\\nMulti-Head Attention")
embed_dim, num_heads = 8, 2
x = torch.randn(1, 3, embed_dim)
mha = MultiHeadAttention(embed_dim, num_heads)
mha_output, mha_weights = mha(x)
print("Input Shape:", x.shape)
print("Number of Heads:", num_heads)
print("Attention Weights Shape:", mha_weights.shape)
print("Multi-Head Attention Output:\\n", mha_output)
print("Output Shape:", mha_output.shape)
