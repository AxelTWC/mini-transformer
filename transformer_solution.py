"""
Mini Transformer - Solution File
=================================

This is the complete solution with all blanks filled in.
Use this to verify your implementation works correctly.

DO NOT look at this until you've tried filling in the blanks yourself!
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(query, key, value, mask=None):
    """Computes scaled dot-product attention."""
    d_k = query.size(-1)
    
    # BLANK 1: Compute attention scores
    scores = torch.matmul(query, key.transpose(-2, -1))
    
    # BLANK 2: Scale by sqrt(d_k)
    scores = scores / math.sqrt(d_k)
    
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    
    # BLANK 3: Softmax
    attention_weights = F.softmax(scores, dim=-1)
    
    # BLANK 4: Weighted sum
    output = torch.matmul(attention_weights, value)
    
    return output, attention_weights


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention mechanism."""
    
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        
        # BLANK 5: Dimension per head
        self.d_k = d_model // num_heads
        
        # BLANK 6: Linear projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # BLANK 7: Project Q, K, V
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)
        
        # BLANK 8: Reshape to (batch, heads, seq_len, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # BLANK 9: Apply attention
        attn_output, attention_weights = scaled_dot_product_attention(Q, K, V, mask)
        
        # BLANK 10: Concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # BLANK 11: Output projection
        output = self.W_o(attn_output)
        
        return output


class PositionalEncoding(nn.Module):
    """Positional Encoding using sine and cosine functions."""
    
    def __init__(self, d_model, max_seq_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_seq_len, d_model)
        
        # BLANK 12: Position indices
        position = torch.arange(0, max_seq_len).unsqueeze(1).float()
        
        # BLANK 13: Division term
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # BLANK 14: Sin for even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        
        # BLANK 15: Cos for odd indices
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        # BLANK 16: Add positional encoding
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network."""
    
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(FeedForward, self).__init__()
        
        # BLANK 17: First linear layer
        self.linear1 = nn.Linear(d_model, d_ff)
        
        # BLANK 18: Second linear layer
        self.linear2 = nn.Linear(d_ff, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # BLANK 19: FFN computation
        x = self.linear2(self.dropout(F.relu(self.linear1(x))))
        return x


class EncoderLayer(nn.Module):
    """Single Transformer Encoder Layer."""
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(EncoderLayer, self).__init__()
        
        # BLANK 20: Multi-head attention
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        
        # BLANK 21: Feed-forward network
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        # BLANK 22: Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # BLANK 23: Self-attention with residual
        attn_output = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # BLANK 24: Feed-forward with residual
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


class TransformerEncoder(nn.Module):
    """Full Transformer Encoder."""
    
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, 
                 max_seq_len=5000, dropout=0.1):
        super(TransformerEncoder, self).__init__()
        
        # BLANK 25: Token embedding
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # BLANK 26: Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # BLANK 27: Encoder layers
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model
        
    def forward(self, x, mask=None):
        # BLANK 28: Embedding with scaling
        x = self.embedding(x) * math.sqrt(self.d_model)
        
        x = self.positional_encoding(x)
        
        # BLANK 29: Pass through layers
        for layer in self.layers:
            x = layer(x, mask)
        
        return x


class DecoderLayer(nn.Module):
    """Single Transformer Decoder Layer."""
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(DecoderLayer, self).__init__()
        
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        # BLANK 30: Cross-attention
        self.cross_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        attn_output = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # BLANK 31: Cross-attention
        cross_attn_output = self.cross_attention(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout(cross_attn_output))
        
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        
        return x


def create_causal_mask(size):
    """Creates a causal (look-ahead) mask for the decoder."""
    # BLANK 32: Causal mask
    mask = torch.triu(torch.ones(size, size), diagonal=1)
    return mask == 0


def test_implementation():
    """Test the transformer implementation."""
    print("Testing Transformer Implementation (Solution)...")
    print("=" * 50)
    
    batch_size = 2
    seq_len = 10
    vocab_size = 1000
    d_model = 64
    num_heads = 4
    num_layers = 2
    d_ff = 256
    
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    try:
        print("\n1. Testing MultiHeadAttention...")
        mha = MultiHeadAttention(d_model, num_heads)
        test_input = torch.randn(batch_size, seq_len, d_model)
        mha_output = mha(test_input, test_input, test_input)
        assert mha_output.shape == (batch_size, seq_len, d_model)
        print("   ✓ MultiHeadAttention works! Output shape:", mha_output.shape)
        
        print("\n2. Testing PositionalEncoding...")
        pe = PositionalEncoding(d_model)
        pe_output = pe(test_input)
        assert pe_output.shape == (batch_size, seq_len, d_model)
        print("   ✓ PositionalEncoding works! Output shape:", pe_output.shape)
        
        print("\n3. Testing FeedForward...")
        ff = FeedForward(d_model, d_ff)
        ff_output = ff(test_input)
        assert ff_output.shape == (batch_size, seq_len, d_model)
        print("   ✓ FeedForward works! Output shape:", ff_output.shape)
        
        print("\n4. Testing EncoderLayer...")
        enc_layer = EncoderLayer(d_model, num_heads, d_ff)
        enc_layer_output = enc_layer(test_input)
        assert enc_layer_output.shape == (batch_size, seq_len, d_model)
        print("   ✓ EncoderLayer works! Output shape:", enc_layer_output.shape)
        
        print("\n5. Testing TransformerEncoder...")
        encoder = TransformerEncoder(vocab_size, d_model, num_heads, num_layers, d_ff)
        encoder_output = encoder(x)
        assert encoder_output.shape == (batch_size, seq_len, d_model)
        print("   ✓ TransformerEncoder works! Output shape:", encoder_output.shape)
        
        print("\n6. Testing DecoderLayer...")
        dec_layer = DecoderLayer(d_model, num_heads, d_ff)
        dec_output = dec_layer(test_input, test_input)
        assert dec_output.shape == (batch_size, seq_len, d_model)
        print("   ✓ DecoderLayer works! Output shape:", dec_output.shape)
        
        print("\n" + "=" * 50)
        print("🎉 All tests passed!")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_implementation()
