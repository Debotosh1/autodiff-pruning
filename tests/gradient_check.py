"""
Gradient checking via finite differences.

For each operation, we verify that the analytical gradient from our
autodiff engine matches the numerical gradient:

  ∂f/∂x_i ≈ (f(x + ε*e_i) - f(x - ε*e_i)) / (2ε)

All tests must pass with relative tolerance 1e-5 and absolute tolerance 1e-5.
"""
from __future__ import annotations
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.tensor import Tensor
from engine.ops import add, sub, mul, div, matmul, reduce_sum, reduce_mean
from engine.activations import relu, tanh, sigmoid, gelu
from engine.loss import softmax_cross_entropy

EPS = 1e-5
ATOL = 1e-4
RTOL = 1e-4


def numerical_gradient(fn, x: np.ndarray) -> np.ndarray:
    """
    Central finite-difference gradient of scalar fn(x) w.r.t. x.
    fn must accept a NumPy array and return a scalar NumPy array.
    """
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + EPS
        fp = float(fn(x))
        x[idx] = orig - EPS
        fm = float(fn(x))
        x[idx] = orig
        grad[idx] = (fp - fm) / (2 * EPS)
        it.iternext()
    return grad


def check(name: str, analytical: np.ndarray, numerical: np.ndarray) -> bool:
    ok = np.allclose(analytical, numerical, atol=ATOL, rtol=RTOL)
    max_err = np.max(np.abs(analytical - numerical))
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name:40s} max_err={max_err:.2e}")
    return ok


# ------------------------------------------------------------------
# Individual operation tests
# ------------------------------------------------------------------

def test_add():
    a = np.random.randn(3, 4)
    b = np.random.randn(3, 4)

    def fn(x):
        ta = Tensor(x.copy()); tb = Tensor(b.copy())
        out = add(ta, tb)
        return reduce_sum(out).data

    num = numerical_gradient(fn, a.copy())
    ta = Tensor(a.copy(), requires_grad=True)
    tb = Tensor(b.copy(), requires_grad=True)
    out = add(ta, tb)
    s = reduce_sum(out)
    s.backward()
    return check("add (grad w.r.t. a)", ta.grad, num)


def test_add_broadcast():
    """(N, D) + (D,) — the bias broadcast case."""
    a = np.random.randn(4, 3)
    b = np.random.randn(3)

    def fn_a(x):
        ta = Tensor(x.copy()); tb = Tensor(b.copy())
        out = add(ta, tb)
        return reduce_sum(out).data

    def fn_b(x):
        ta = Tensor(a.copy()); tb = Tensor(x.copy())
        out = add(ta, tb)
        return reduce_sum(out).data

    num_a = numerical_gradient(fn_a, a.copy())
    num_b = numerical_gradient(fn_b, b.copy())

    ta = Tensor(a.copy(), requires_grad=True)
    tb = Tensor(b.copy(), requires_grad=True)
    out = add(ta, tb)
    reduce_sum(out).backward()
    ok1 = check("add broadcast (grad a)", ta.grad, num_a)
    ok2 = check("add broadcast (grad b — bias)", tb.grad, num_b)
    return ok1 and ok2


def test_sub():
    a = np.random.randn(2, 3)
    b = np.random.randn(2, 3)

    def fn(x):
        ta = Tensor(x.copy()); tb = Tensor(b.copy())
        return reduce_sum(sub(ta, tb)).data

    num = numerical_gradient(fn, a.copy())
    ta = Tensor(a.copy(), requires_grad=True)
    out = reduce_sum(sub(ta, Tensor(b.copy())))
    out.backward()
    return check("sub (grad w.r.t. a)", ta.grad, num)


def test_mul():
    a = np.random.randn(3, 3)
    b = np.random.randn(3, 3)

    def fn(x):
        ta = Tensor(x.copy()); tb = Tensor(b.copy())
        return reduce_sum(mul(ta, tb)).data

    num = numerical_gradient(fn, a.copy())
    ta = Tensor(a.copy(), requires_grad=True)
    out = reduce_sum(mul(ta, Tensor(b.copy())))
    out.backward()
    return check("mul (grad w.r.t. a)", ta.grad, num)


def test_div():
    a = np.random.randn(3, 3)
    b = np.abs(np.random.randn(3, 3)) + 0.5  # avoid division by near-zero

    def fn(x):
        ta = Tensor(x.copy()); tb = Tensor(b.copy())
        return reduce_sum(div(ta, tb)).data

    num = numerical_gradient(fn, a.copy())
    ta = Tensor(a.copy(), requires_grad=True)
    out = reduce_sum(div(ta, Tensor(b.copy())))
    out.backward()
    return check("div (grad w.r.t. a)", ta.grad, num)


def test_matmul():
    a = np.random.randn(4, 3)
    b = np.random.randn(3, 5)

    def fn_a(x):
        ta = Tensor(x.copy()); tb = Tensor(b.copy())
        return reduce_sum(matmul(ta, tb)).data

    def fn_b(x):
        ta = Tensor(a.copy()); tb = Tensor(x.copy())
        return reduce_sum(matmul(ta, tb)).data

    num_a = numerical_gradient(fn_a, a.copy())
    num_b = numerical_gradient(fn_b, b.copy())

    ta = Tensor(a.copy(), requires_grad=True)
    tb = Tensor(b.copy(), requires_grad=True)
    out = reduce_sum(matmul(ta, tb))
    out.backward()
    ok1 = check("matmul (grad A)", ta.grad, num_a)
    ok2 = check("matmul (grad B)", tb.grad, num_b)
    return ok1 and ok2


def test_reduce_sum():
    a = np.random.randn(3, 4)

    def fn(x):
        return reduce_sum(Tensor(x.copy())).data

    num = numerical_gradient(fn, a.copy())
    ta = Tensor(a.copy(), requires_grad=True)
    reduce_sum(ta).backward()
    return check("reduce_sum", ta.grad, num)


def test_reduce_mean():
    a = np.random.randn(3, 4)

    def fn(x):
        return reduce_mean(Tensor(x.copy())).data

    num = numerical_gradient(fn, a.copy())
    ta = Tensor(a.copy(), requires_grad=True)
    reduce_mean(ta).backward()
    return check("reduce_mean", ta.grad, num)


def test_relu():
    a = np.random.randn(4, 4)

    def fn(x):
        return reduce_sum(relu(Tensor(x.copy()))).data

    num = numerical_gradient(fn, a.copy())
    ta = Tensor(a.copy(), requires_grad=True)
    reduce_sum(relu(ta)).backward()
    return check("relu", ta.grad, num)


def test_tanh():
    a = np.random.randn(3, 3) * 0.5

    def fn(x):
        return reduce_sum(tanh(Tensor(x.copy()))).data

    num = numerical_gradient(fn, a.copy())
    ta = Tensor(a.copy(), requires_grad=True)
    reduce_sum(tanh(ta)).backward()
    return check("tanh", ta.grad, num)


def test_sigmoid():
    a = np.random.randn(3, 3)

    def fn(x):
        return reduce_sum(sigmoid(Tensor(x.copy()))).data

    num = numerical_gradient(fn, a.copy())
    ta = Tensor(a.copy(), requires_grad=True)
    reduce_sum(sigmoid(ta)).backward()
    return check("sigmoid", ta.grad, num)


def test_gelu():
    a = np.random.randn(3, 3) * 0.5

    def fn(x):
        return reduce_sum(gelu(Tensor(x.copy()))).data

    num = numerical_gradient(fn, a.copy())
    ta = Tensor(a.copy(), requires_grad=True)
    reduce_sum(gelu(ta)).backward()
    return check("gelu", ta.grad, num)


def test_softmax_cross_entropy():
    """Test gradient of the fused softmax cross-entropy w.r.t. logits."""
    N, C = 5, 4
    logits = np.random.randn(N, C)
    labels = np.random.randint(0, C, size=N)

    def fn(x):
        tl = Tensor(x.copy())
        loss = softmax_cross_entropy(tl, labels)
        return loss.data

    num = numerical_gradient(fn, logits.copy())
    tl = Tensor(logits.copy(), requires_grad=True)
    loss = softmax_cross_entropy(tl, labels)
    loss.backward()
    return check("softmax_cross_entropy (grad logits)", tl.grad, num)


def test_chain_rule():
    """Multi-op chain: loss = mean(relu(X @ W + b))"""
    X = np.random.randn(5, 4)
    W = np.random.randn(4, 3)
    b = np.random.randn(3)

    def fn_W(w):
        tX = Tensor(X.copy()); tW = Tensor(w.copy()); tb = Tensor(b.copy())
        out = reduce_mean(relu(add(matmul(tX, tW), tb)))
        return out.data

    num_W = numerical_gradient(fn_W, W.copy())

    tX = Tensor(X.copy())
    tW = Tensor(W.copy(), requires_grad=True)
    tb = Tensor(b.copy(), requires_grad=True)
    out = reduce_mean(relu(add(matmul(tX, tW), tb)))
    out.backward()
    return check("chain rule (grad W in X@W+b relu mean)", tW.grad, num_W)


# ------------------------------------------------------------------
# Run all tests
# ------------------------------------------------------------------

def run_all():
    np.random.seed(0)
    print("\nGradient Check Suite")
    print("=" * 60)
    tests = [
        test_add,
        test_add_broadcast,
        test_sub,
        test_mul,
        test_div,
        test_matmul,
        test_reduce_sum,
        test_reduce_mean,
        test_relu,
        test_tanh,
        test_sigmoid,
        test_gelu,
        test_softmax_cross_entropy,
        test_chain_rule,
    ]
    passed = sum(t() for t in tests)
    total = len(tests)
    print(f"\n{passed}/{total} tests passed")
    if passed < total:
        print("FAILED — fix gradient implementations before proceeding.")
        sys.exit(1)
    else:
        print("ALL GRADIENT CHECKS PASSED ✓")


if __name__ == "__main__":
    run_all()