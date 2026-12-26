# Changelog

## 0.2.0

Impossible head counts are refused, and empty input no longer panics.

- Breaking: `MultiHeadAttention::new` returns `Option`. Before, 8 heads over 4 dimensions gave all zeros.
- Empty or mismatched matrices give empty results.
- `ternary_compatibility` of empty slices is 0, not NaN.
