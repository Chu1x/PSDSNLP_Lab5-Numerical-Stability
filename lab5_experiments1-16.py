import numpy as np
import torch

# =============================================================================
# Q9 - Experiment 1: Loss of precision (float32, float64, pure Python)
# =============================================================================
print("=" * 60)
print("Q9 - Loss of Precision")
print("=" * 60)

# float32
a32, b32, c32 = np.float32(1e8), np.float32(-1e8), np.float32(1)
print(f"[float32]  (a+b)+c = {(a32 + b32) + c32}")
print(f"[float32]  a+(b+c) = {a32 + (b32 + c32)}")

# float64
a64, b64, c64 = np.float64(1e8), np.float64(-1e8), np.float64(1)
print(f"[float64]  (a+b)+c = {(a64 + b64) + c64}")
print(f"[float64]  a+(b+c) = {a64 + (b64 + c64)}")

# pure Python
a, b, c = 1e8, -1e8, 1
print(f"[Python ]  (a+b)+c = {(a + b) + c}")
print(f"[Python ]  a+(b+c) = {a + (b + c)}")

# =============================================================================
# Q10 - Why is 0.1 + 0.2 != 0.3?
# =============================================================================
print("\n" + "=" * 60)
print("Q10 - Floating-Point Comparison")
print("=" * 60)

x = 0.1 + 0.2
y = 0.3
print(f"x = 0.1 + 0.2 = {x:.20f}")
print(f"y = 0.3       = {y:.20f}")
print(f"x == y : {x == y}")
print(f"Difference: {x - y:.2e}")

# =============================================================================
# Q11 - Overflow and Underflow
# =============================================================================
print("\n" + "=" * 60)
print("Q11 - Overflow and Underflow")
print("=" * 60)

x_exp = np.exp(1000)
y_exp = np.exp(-1000)
print(f"np.exp(1000)  = {x_exp}   <-- OVERFLOW (too large, becomes inf)")
print(f"np.exp(-1000) = {y_exp}   <-- UNDERFLOW (too small, becomes 0.0)")

# =============================================================================
# Q12 - Catastrophic Cancellation
# =============================================================================
print("\n" + "=" * 60)
print("Q12 - Catastrophic Cancellation")
print("=" * 60)

x_val = 1e8
y_naive = np.sqrt(x_val + 1) - np.sqrt(x_val)
# Stable version using algebraic identity: sqrt(x+1) - sqrt(x) = 1 / (sqrt(x+1) + sqrt(x))
y_stable = 1.0 / (np.sqrt(x_val + 1) + np.sqrt(x_val))
print(f"Naive  result: {y_naive}")
print(f"Stable result: {y_stable}")
print(f"Difference:    {abs(y_naive - y_stable):.2e}")

# =============================================================================
# Q13 - Naive Softmax: What goes wrong?
# =============================================================================
print("\n" + "=" * 60)
print("Q13 - Naive Softmax")
print("=" * 60)

def softmax_naive(x):
    return np.exp(x) / np.sum(np.exp(x))

x_soft = np.array([1000.0, 1001.0, 1002.0])
result_naive = softmax_naive(x_soft)
print(f"Naive softmax([1000, 1001, 1002]) = {result_naive}")
print("→ np.exp(1000) overflows to inf, so the result is nan")

# =============================================================================
# Q14 - Softmax by hand (small vector)
# =============================================================================
print("\n" + "=" * 60)
print("Q14 - Softmax by Hand")
print("=" * 60)

x_hand = np.array([1.0, 2.0, 3.0])
exp_vals = np.exp(x_hand)
softmax_hand = exp_vals / np.sum(exp_vals)
print(f"Input:      {x_hand}")
print(f"exp(x):     {np.round(exp_vals, 4)}")
print(f"sum(exp):   {np.sum(exp_vals):.4f}")
print(f"softmax(x): {np.round(softmax_hand, 4)}")
print(f"Sum check:  {np.sum(softmax_hand):.6f}  (should be 1.0)")

# =============================================================================
# Q15 - Naive vs Stable vs PyTorch Softmax
# =============================================================================
print("\n" + "=" * 60)
print("Q15 - Naive vs Stable vs PyTorch")
print("=" * 60)

def softmax_stable(x):
    z = x - np.max(x)
    return np.exp(z) / np.sum(np.exp(z))

x_test = np.array([1000.0, 1001.0, 1002.0])

print(f"Naive  softmax: {softmax_naive(x_test)}")
print(f"Stable softmax: {softmax_stable(x_test)}")

x_torch = torch.tensor([1000.0, 1001.0, 1002.0])
print(f"PyTorch softmax: {torch.softmax(x_torch, dim=0).numpy()}")

# =============================================================================
# Q16 - Why does subtracting the max fix the problem?
# =============================================================================
print("\n" + "=" * 60)
print("Q16 - Why Subtracting Max Works")
print("=" * 60)

x_demo = np.array([1000.0, 1001.0, 1002.0])
z_demo = x_demo - np.max(x_demo)
print(f"Original x:       {x_demo}")
print(f"After subtracting max: {z_demo}  → values are now [-2, -1, 0]")
print(f"exp(z):           {np.round(np.exp(z_demo), 6)}")
print(f"No overflow, result is valid: {softmax_stable(x_demo)}")
print("\nMathematical proof:")
print("  softmax(x)_i = exp(x_i) / Σ exp(x_j)")
print("  = exp(x_i - c) / Σ exp(x_j - c)   for any constant c")
print("  Setting c = max(x) ensures all exponents ≤ 0 → no overflow.")
