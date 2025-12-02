"""
Mini Transformer - Learn to Build a Transformer from Scratch
============================================================

This is an educational exercise to help you understand how Transformers work.
Throughout this file, you'll find blanks marked with `____` that you need to fill in.
The correct answers are provided in the comments below each blank.

Instructions:
1. Read through the code and understand the structure
2. Try to fill in each blank yourself before looking at the answer
3. Each blank has a comment below explaining the answer
4. After filling in all blanks, run the file to test your implementation

Key Concepts Covered:
- Scaled Dot-Product Attention
- Multi-Head Attention
- Positional Encoding
- Feed Forward Networks
- Transformer Encoder Layer
- Full Transformer Model
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# PART 1: Scaled Dot-Product Attention
# ==============================================================================
# The core attention mechanism: Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V

def scaled_dot_product_attention(query, key, value, mask=None):
    """
    Computes scaled dot-product attention.
    
    Args:
        query: Query tensor of shape (batch, heads, seq_len, d_k)
        key: Key tensor of shape (batch, heads, seq_len, d_k)
        value: Value tensor of shape (batch, heads, seq_len, d_v)
        mask: Optional mask tensor
    
    Returns:
        output: Attention output
        attention_weights: Attention weights for visualization
    """
    # Get the dimension of the key vectors for scaling
    d_k = query.size(-1)
    
    # BLANK 1: Compute attention scores by matrix multiplication of Q and K^T
    # Hint: Use torch.matmul and transpose the last two dimensions of key
    scores = ____
    # Answer: scores = torch.matmul(query, key.transpose(-2, -1))
    
    # BLANK 2: Scale the scores by sqrt(d_k) to prevent gradients from becoming too small
    # Hint: Divide scores by the square root of d_k
    scores = ____
    # Answer: scores = scores / math.sqrt(d_k)
    
    # Apply mask if provided (used for padding and causal attention)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    
    # BLANK 3: Apply softmax to get attention weights (probabilities)
    # Hint: Apply softmax along the last dimension
    attention_weights = ____
    # Answer: attention_weights = F.softmax(scores, dim=-1)
    
    # BLANK 4: Multiply attention weights by values to get the output
    # Hint: Use matrix multiplication between attention_weights and value
    output = ____
    # Answer: output = torch.matmul(attention_weights, value)
    
    return output, attention_weights


# ==============================================================================
# PART 2: Multi-Head Attention
# ==============================================================================
# Instead of one attention function, we project Q, K, V h times with different 
# learned projections, perform attention in parallel, and concatenate results.

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism.
    
    Multi-head attention allows the model to jointly attend to information
    from different representation subspaces at different positions.
    """
    
    def __init__(self, d_model, num_heads):
        """
        Args:
            d_model: Dimension of the model (embedding dimension)
            num_heads: Number of attention heads
        """
        super(MultiHeadAttention, self).__init__()
        
        # Ensure d_model is divisible by num_heads
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        
        # BLANK 5: Calculate the dimension per head
        # Hint: Divide d_model by the number of heads
        self.d_k = ____
        # Answer: self.d_k = d_model // num_heads
        
        # Linear projections for Q, K, V and output
        # BLANK 6: Create linear layers for projecting queries, keys, and values
        # Hint: Each should project from d_model to d_model
        self.W_q = ____
        self.W_k = ____
        self.W_v = ____
        self.W_o = ____
        # Answer: self.W_q = nn.Linear(d_model, d_model)
        # Answer: self.W_k = nn.Linear(d_model, d_model)
        # Answer: self.W_v = nn.Linear(d_model, d_model)
        # Answer: self.W_o = nn.Linear(d_model, d_model)
        
    def forward(self, query, key, value, mask=None):
        """
        Forward pass of multi-head attention.
        
        Args:
            query: Query tensor of shape (batch, seq_len, d_model)
            key: Key tensor of shape (batch, seq_len, d_model)
            value: Value tensor of shape (batch, seq_len, d_model)
            mask: Optional mask tensor
        
        Returns:
            output: Attention output of shape (batch, seq_len, d_model)
        """
        batch_size = query.size(0)
        
        # 1. Linear projections
        # BLANK 7: Project query, key, value using the linear layers
        Q = ____
        K = ____
        V = ____
        # Answer: Q = self.W_q(query)
        # Answer: K = self.W_k(key)
        # Answer: V = self.W_v(value)
        
        # 2. Reshape to (batch, num_heads, seq_len, d_k)
        # BLANK 8: Reshape Q, K, V to split into multiple heads
        # Hint: Use view to reshape, then transpose to get (batch, heads, seq_len, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).____
        K = K.view(batch_size, -1, self.num_heads, self.d_k).____
        V = V.view(batch_size, -1, self.num_heads, self.d_k).____
        # Answer: Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        # Answer: K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        # Answer: V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # 3. Apply scaled dot-product attention
        # BLANK 9: Call the scaled_dot_product_attention function
        attn_output, attention_weights = ____
        # Answer: attn_output, attention_weights = scaled_dot_product_attention(Q, K, V, mask)
        
        # 4. Reshape back: (batch, num_heads, seq_len, d_k) -> (batch, seq_len, d_model)
        # BLANK 10: Concatenate the heads back together
        # Hint: Transpose dimensions 1 and 2, make contiguous, then view to combine heads
        attn_output = ____
        # Answer: attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # 5. Final linear projection
        # BLANK 11: Apply the output projection
        output = ____
        # Answer: output = self.W_o(attn_output)
        
        return output


# ==============================================================================
# PART 3: Positional Encoding
# ==============================================================================
# Since the Transformer has no recurrence, we need to inject position information.
# PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
# PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

class PositionalEncoding(nn.Module):
    """
    Positional Encoding using sine and cosine functions.
    
    This allows the model to learn to attend by relative positions,
    since PE(pos+k) can be represented as a linear function of PE(pos).
    """
    
    def __init__(self, d_model, max_seq_len=5000, dropout=0.1):
        """
        Args:
            d_model: Dimension of the model
            max_seq_len: Maximum sequence length to pre-compute
            dropout: Dropout probability
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_seq_len, d_model)
        
        # BLANK 12: Create position indices (0, 1, 2, ..., max_seq_len-1)
        # Hint: Use torch.arange and unsqueeze to get shape (max_seq_len, 1)
        position = ____
        # Answer: position = torch.arange(0, max_seq_len).unsqueeze(1).float()
        
        # BLANK 13: Create the division term for the frequencies
        # Hint: Use torch.exp and torch.arange for the formula: exp(-log(10000) * (2i) / d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * ____) 
        # Answer: div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # BLANK 14: Apply sin to even indices
        pe[:, 0::2] = ____
        # Answer: pe[:, 0::2] = torch.sin(position * div_term)
        
        # BLANK 15: Apply cos to odd indices
        pe[:, 1::2] = ____
        # Answer: pe[:, 1::2] = torch.cos(position * div_term)
        
        # Add batch dimension and register as buffer (not a parameter)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        Add positional encoding to input embeddings.
        
        Args:
            x: Input embeddings of shape (batch, seq_len, d_model)
        
        Returns:
            Embeddings with positional encoding added
        """
        # BLANK 16: Add positional encoding to input
        # Hint: Slice the pre-computed pe to match input sequence length
        x = x + ____
        # Answer: x = x + self.pe[:, :x.size(1)]
        
        return self.dropout(x)


# ==============================================================================
# PART 4: Feed Forward Network
# ==============================================================================
# FFN(x) = max(0, xW1 + b1)W2 + b2
# Two linear transformations with a ReLU activation in between.

class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.
    
    This applies the same feed-forward network independently to each position.
    The inner layer has dimension d_ff (typically 4 * d_model).
    """
    
    def __init__(self, d_model, d_ff, dropout=0.1):
        """
        Args:
            d_model: Dimension of the model
            d_ff: Dimension of the feed-forward inner layer
            dropout: Dropout probability
        """
        super(FeedForward, self).__init__()
        
        # BLANK 17: Create the first linear layer (d_model -> d_ff)
        self.linear1 = ____
        # Answer: self.linear1 = nn.Linear(d_model, d_ff)
        
        # BLANK 18: Create the second linear layer (d_ff -> d_model)
        self.linear2 = ____
        # Answer: self.linear2 = nn.Linear(d_ff, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        """
        Forward pass of feed-forward network.
        
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
        
        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        # BLANK 19: Apply the feed-forward network
        # Hint: linear1 -> relu -> dropout -> linear2
        x = ____
        # Answer: x = self.linear2(self.dropout(F.relu(self.linear1(x))))
        
        return x


# ==============================================================================
# PART 5: Encoder Layer
# ==============================================================================
# Each encoder layer consists of:
# 1. Multi-head self-attention (with residual connection and layer norm)
# 2. Feed-forward network (with residual connection and layer norm)

class EncoderLayer(nn.Module):
    """
    Single Transformer Encoder Layer.
    
    Implements: LayerNorm(x + MultiHeadAttention(x)) -> LayerNorm(x + FFN(x))
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        """
        Args:
            d_model: Dimension of the model
            num_heads: Number of attention heads
            d_ff: Dimension of the feed-forward inner layer
            dropout: Dropout probability
        """
        super(EncoderLayer, self).__init__()
        
        # BLANK 20: Create multi-head attention layer
        self.self_attention = ____
        # Answer: self.self_attention = MultiHeadAttention(d_model, num_heads)
        
        # BLANK 21: Create feed-forward network
        self.feed_forward = ____
        # Answer: self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        # Layer normalization layers
        # BLANK 22: Create two layer normalization layers
        self.norm1 = ____
        self.norm2 = ____
        # Answer: self.norm1 = nn.LayerNorm(d_model)
        # Answer: self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        """
        Forward pass of encoder layer.
        
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask
        
        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        # BLANK 23: Apply self-attention with residual connection and layer norm
        # Hint: First compute attention output, then apply: norm(x + dropout(attn_output))
        attn_output = ____
        x = ____
        # Answer: attn_output = self.self_attention(x, x, x, mask)
        # Answer: x = self.norm1(x + self.dropout(attn_output))
        
        # BLANK 24: Apply feed-forward with residual connection and layer norm
        # Hint: Similar pattern as above
        ff_output = ____
        x = ____
        # Answer: ff_output = self.feed_forward(x)
        # Answer: x = self.norm2(x + self.dropout(ff_output))
        
        return x


# ==============================================================================
# PART 6: Full Transformer Encoder
# ==============================================================================
# Stack of N encoder layers with embeddings and positional encoding

class TransformerEncoder(nn.Module):
    """
    Full Transformer Encoder.
    
    Combines:
    - Token embeddings
    - Positional encoding
    - Stack of N encoder layers
    """
    
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, 
                 max_seq_len=5000, dropout=0.1):
        """
        Args:
            vocab_size: Size of vocabulary
            d_model: Dimension of the model
            num_heads: Number of attention heads
            num_layers: Number of encoder layers
            d_ff: Dimension of the feed-forward inner layer
            max_seq_len: Maximum sequence length
            dropout: Dropout probability
        """
        super(TransformerEncoder, self).__init__()
        
        # BLANK 25: Create token embedding layer
        # Hint: Use nn.Embedding
        self.embedding = ____
        # Answer: self.embedding = nn.Embedding(vocab_size, d_model)
        
        # BLANK 26: Create positional encoding
        self.positional_encoding = ____
        # Answer: self.positional_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # BLANK 27: Create a stack of encoder layers
        # Hint: Use nn.ModuleList to create num_layers encoder layers
        self.layers = ____
        # Answer: self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model
        
    def forward(self, x, mask=None):
        """
        Forward pass of transformer encoder.
        
        Args:
            x: Input token indices of shape (batch, seq_len)
            mask: Optional attention mask
        
        Returns:
            Encoded representations of shape (batch, seq_len, d_model)
        """
        # BLANK 28: Apply embedding and scale by sqrt(d_model)
        # Hint: This scaling helps with training stability
        x = self.embedding(x) * ____
        # Answer: x = self.embedding(x) * math.sqrt(self.d_model)
        
        # Apply positional encoding
        x = self.positional_encoding(x)
        
        # BLANK 29: Pass through each encoder layer
        # Hint: Loop through self.layers
        for layer in ____:
            x = layer(x, mask)
        # Answer: for layer in self.layers:
        
        return x


# ==============================================================================
# PART 7: Complete Transformer (Encoder-Decoder) - BONUS
# ==============================================================================

class DecoderLayer(nn.Module):
    """
    Single Transformer Decoder Layer.
    
    Implements:
    1. Masked self-attention
    2. Cross-attention to encoder output
    3. Feed-forward network
    (All with residual connections and layer normalization)
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(DecoderLayer, self).__init__()
        
        # BLANK 30: Create three sub-layers for decoder
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.cross_attention = ____  # Attention to encoder output
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        # Answer: self.cross_attention = MultiHeadAttention(d_model, num_heads)
        
        # Three layer norms for three sub-layers
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        Forward pass of decoder layer.
        
        Args:
            x: Decoder input
            encoder_output: Output from encoder
            src_mask: Mask for encoder output
            tgt_mask: Mask for decoder input (causal mask)
        """
        # Masked self-attention
        attn_output = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # BLANK 31: Cross-attention
        # Hint: Query from decoder, Key and Value from encoder
        cross_attn_output = ____
        x = self.norm2(x + self.dropout(cross_attn_output))
        # Answer: cross_attn_output = self.cross_attention(x, encoder_output, encoder_output, src_mask)
        
        # Feed-forward
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        
        return x


# ==============================================================================
# TESTING YOUR IMPLEMENTATION
# ==============================================================================

def create_causal_mask(size):
    """Creates a causal (look-ahead) mask for the decoder."""
    # BLANK 32: Create an upper triangular mask
    # Hint: Use torch.triu to create upper triangular matrix
    mask = torch.triu(torch.ones(size, size), diagonal=1)
    return ____
    # Answer: return mask == 0  # Returns True where we should attend


def test_implementation():
    """Test your transformer implementation."""
    print("Testing Transformer Implementation...")
    print("=" * 50)
    
    # Hyperparameters
    batch_size = 2
    seq_len = 10
    vocab_size = 1000
    d_model = 64
    num_heads = 4
    num_layers = 2
    d_ff = 256
    
    # Create random input tokens
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    try:
        # Test Multi-Head Attention
        print("\n1. Testing MultiHeadAttention...")
        mha = MultiHeadAttention(d_model, num_heads)
        test_input = torch.randn(batch_size, seq_len, d_model)
        mha_output = mha(test_input, test_input, test_input)
        assert mha_output.shape == (batch_size, seq_len, d_model)
        print("   ✓ MultiHeadAttention works! Output shape:", mha_output.shape)
        
        # Test Positional Encoding
        print("\n2. Testing PositionalEncoding...")
        pe = PositionalEncoding(d_model)
        pe_output = pe(test_input)
        assert pe_output.shape == (batch_size, seq_len, d_model)
        print("   ✓ PositionalEncoding works! Output shape:", pe_output.shape)
        
        # Test Feed Forward
        print("\n3. Testing FeedForward...")
        ff = FeedForward(d_model, d_ff)
        ff_output = ff(test_input)
        assert ff_output.shape == (batch_size, seq_len, d_model)
        print("   ✓ FeedForward works! Output shape:", ff_output.shape)
        
        # Test Encoder Layer
        print("\n4. Testing EncoderLayer...")
        enc_layer = EncoderLayer(d_model, num_heads, d_ff)
        enc_layer_output = enc_layer(test_input)
        assert enc_layer_output.shape == (batch_size, seq_len, d_model)
        print("   ✓ EncoderLayer works! Output shape:", enc_layer_output.shape)
        
        # Test Full Transformer Encoder
        print("\n5. Testing TransformerEncoder...")
        encoder = TransformerEncoder(vocab_size, d_model, num_heads, num_layers, d_ff)
        encoder_output = encoder(x)
        assert encoder_output.shape == (batch_size, seq_len, d_model)
        print("   ✓ TransformerEncoder works! Output shape:", encoder_output.shape)
        
        print("\n" + "=" * 50)
        print("🎉 Congratulations! All tests passed!")
        print("Your transformer implementation is working correctly!")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("   Some blanks may not be filled in correctly.")
        print("   Check the Answer comments for guidance.")


if __name__ == "__main__":
    test_implementation()
