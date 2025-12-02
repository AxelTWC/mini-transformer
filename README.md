# mini-transformer

Learn how to build a Transformer from scratch! 🤖

## Overview

This repository provides an educational exercise to help you understand how Transformers work. The main file `transformer.py` contains fill-in-the-blank code where key implementation details are marked with `____` and the answers are provided in comments below each blank.

## Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### Learning Exercise

1. Open `transformer.py` and read through the code
2. Try to fill in each `____` blank yourself before looking at the answer
3. Each blank has a comment below explaining the correct answer
4. After filling in all blanks, run the tests to verify your implementation:

```bash
python transformer.py
```

### Solution

If you get stuck or want to verify your implementation, check `transformer_solution.py` for the complete working solution.

```bash
python transformer_solution.py
```

## What You'll Learn

The exercise covers all the key components of a Transformer:

1. **Scaled Dot-Product Attention** - The core attention mechanism: `Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V`
2. **Multi-Head Attention** - Parallel attention heads for different representation subspaces
3. **Positional Encoding** - Sine/cosine encodings to inject position information
4. **Feed Forward Networks** - Position-wise fully connected layers
5. **Encoder Layer** - Self-attention + FFN with residual connections and layer norm
6. **Full Transformer Encoder** - Stacking it all together
7. **Decoder Layer** (Bonus) - Including cross-attention to encoder output

## Exercise Structure

There are 32 blanks to fill in, organized by component:

| Component | Blanks |
|-----------|--------|
| Scaled Dot-Product Attention | 1-4 |
| Multi-Head Attention | 5-11 |
| Positional Encoding | 12-16 |
| Feed Forward Network | 17-19 |
| Encoder Layer | 20-24 |
| Transformer Encoder | 25-29 |
| Decoder Layer (Bonus) | 30-32 |

## Reference

This implementation follows the architecture described in:
- ["Attention Is All You Need" (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)

## License

MIT