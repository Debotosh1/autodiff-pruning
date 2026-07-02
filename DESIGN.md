# DESIGN.md — Self-Pruning Network: Architecture & Decisions

## 1. Importance Criterion Derivation

### Why Saliency (|w × ∇w|) Approximates Loss Change from Removing a Connection

We want to rank connections by the expected **increase in loss** if they are removed.

**Formal setup:**
Let `L(W)` be the training loss and let `w_ij` be a single weight. Removing it corresponds to setting `w_ij → 0`, i.e. a perturbation of `Δw_ij = -w_ij`.

**First-order Taylor expansion of the loss change:**
```
ΔL ≈ (∂L/∂w_ij) · Δw_ij = (∂L/∂w_ij) · (-w_ij) = -w_ij · ∂L/∂w_ij
```

Since we only care about the *magnitude* of the impact (not the direction), the saliency score is:
```
S_ij = |w_ij · ∂L/∂w_ij|
```

This is a first-order approximation to |ΔL| from removing connection `(i,j)`.

**Why is this better than magnitude-only (`|w_ij|`)?**

Magnitude pruning assumes: large weight → important. This is wrong when:
- A large weight sits at the end of a path that is otherwise dead (small upstream activations → near-zero gradient → near-zero `∂L/∂w_ij`).
- Two weights have similar magnitudes but very different sensitivities.

Saliency captures both scale and sensitivity: `S_ij` is large only when `w_ij` is both large *and* influences the loss.

**Connection to Taylor expansion of loss (Molchanov et al., 2017):**
The second-order term requires the Hessian, which is expensive. The first-order term `|w·g|` is a computationally cheap, theoretically grounded approximation. We use an EMA over mini-batches to reduce gradient noise:
```
S_t = α · S_{t-1} + (1-α) · |w · g|
```
with `α = 0.9`. This amortizes the variance from stochastic gradients without requiring full-batch gradients.

**For pruned weights (w=0):** Since the weight is zero, `|w·g| = 0` always. For the *revival* signal we fall back to `|g|` alone (the gradient that *would* arrive if the weight were revived). This is coherent: a pruned weight that is on a high-gradient path should be revivable.

---

## 2. What the Engine Computes as "The Gradient of a Masked Weight" — and Why

### The choice
When a weight `w_ij` is pruned (masked to zero), our engine sets `grad[i,j] = 0` in `Tensor.accumulate_grad`.

### Why this is correct

The computation graph for a pruned weight is:
```
w_ij = 0  (forced)  →  forward contribution = 0
```

From the chain rule, `∂L/∂w_ij` through the forward path is non-zero (the path still exists in the graph; we multiplied by the *value* zero, not by a structural "no connection"). However:

1. **Mathematical consistency:** The weight was forced to zero before the forward pass. Its *effective* contribution to the loss is zero. A weight that contributes zero to every term in the forward pass has no marginal influence on the loss — the correct gradient in the sense of "how much does a small perturbation of `w_ij` change the loss" is still non-zero (it's the latent gradient). But for the purpose of training, we want the optimizer to see *zero gradient* so it does not move the weight.

2. **Optimizer correctness:** If we passed the non-zero latent gradient to Adam, Adam would update `m1` and `m2` with a real signal, moving the masked weight away from zero. The next `apply_mask()` would force it back to zero — but now `m1` is non-zero and "remembers" a gradient for a weight that never actually moved. On revival, the weight would take an anomalously large first step based on phantom gradient history. **This is the bug the challenge is warning about.**

3. **Our fix:** By zeroing the gradient of pruned weights, Adam's moments decay naturally via `β1^t → 0` and `β2^t → 0` while the weight is pruned. On revival, the moments are partially decayed — a conservative, well-defined starting point. The weight can immediately receive real gradient signals and begin training without a corrupted warm-start.

4. **Alternative considered:** Reset moments to zero on revival. This is also correct, but it wastes any useful curvature information from before pruning. Natural decay is a gentler middle ground.

### The test in `tests/mask_test.py`
`test_revival_does_not_corrupt_moments()` and `test_gradient_zero_for_pruned()` directly verify this property. The former checks that training proceeds normally (loss decreases) after a revived weight's moments have decayed during pruning.

---

## 3. Where the Autodiff Engine Bottlenecks, and How to Optimize It

### Current bottlenecks

1. **Python-level graph traversal.** The topological sort (`build_topo`) in `backward()` is pure Python recursion over a list of Tensor objects. For a 3-layer MLP, this visits ~O(depth × width) nodes per backward pass — fast for our scale, but quadratic in depth for deep networks.

2. **Per-operation Python function call overhead.** Every `add`, `matmul`, etc. creates a Python closure and a new Tensor object. With mini-batch size 64 and a 3-layer MLP, this is ~15–20 closure allocations per forward pass. NumPy handles the actual math fast, but Python overhead dominates at small tensor sizes.

3. **NumPy in-place mutation of `.data`.** `apply_mask()` copies and multiplies `data` by the mask on every forward pass (O(n_weights)). For 90% sparsity, 90% of that work is multiplying by zero.

4. **No batching of operations.** We compute `matmul(X, W.T)` in pure NumPy. For sparse W at high sparsity (>80%), a CSR sparse-matrix multiply would be 5–10× faster. We use dense operations and note this explicitly in the cost measurement.

### How to optimize

| Bottleneck | Fix |
|---|---|
| Python graph traversal | Pre-compile the backward tape to a flat list once (static graph mode). Re-use it for subsequent passes with the same graph topology. |
| Python closure overhead | Fuse common patterns (Linear = matmul + add) into a single op. Or use `ctypes` / Cython for the inner loop. |
| Dense masked multiply | Use `scipy.sparse.csr_matrix` for weights with >50% sparsity. Measure the crossover point — at <50% sparsity, dense is faster due to CSR overhead. |
| Mask application | Cache `W * mask` as a pre-multiplied array; only recompute when the mask changes. |

For production at AQUA's scale, the right answer is to compile to XLA/Triton and use structured sparsity (2:4 or block sparsity) that maps to hardware-accelerated kernels on A100/H100 GPUs.

---

## 4. Serving a Self-Pruned Model in a Multi-Tenant Inference Service

### Key considerations for AQUA's use case

**1. Sparse weight storage and kernel selection**

A 90%-sparse MLP has 10% of its weights non-zero. Store the final model as CSR (Compressed Sparse Row) or in the NVIDIA 2:4 sparse format. At inference time:
- For batch size 1 (single-agent turn): dense is usually faster due to CSR overhead at tiny batch sizes. Keep a dense version for low-latency single-turn inference.
- For batched inference (e.g., 32+ concurrent agents): CSR matmul pays off significantly at >70% sparsity.

**2. Multi-tenant isolation**

Each tenant's pruned model has a different sparsity pattern. Options:
- **Model sharding by tenant:** Each tenant owns a model slot. Sparsity is per-slot; cache the sparse weight matrices per tenant.
- **Adapter-based approach:** Keep a shared dense base model; each tenant's pruning mask is a small metadata attachment (~1 bit per weight = 50KB for a 400K-weight model). Apply the mask on load.
- **Batching tenants with similar sparsity patterns:** Route requests from tenants whose weight masks overlap to the same inference worker — shared memory locality.

**3. Cache hierarchy**

Hot (frequently called) models → L2/L3 CPU cache. For a 90%-sparse 400K-weight model at float16, active weights = ~40K × 2 bytes = 80KB — fits in L2 cache of most modern CPUs. This is a concrete advantage over the dense baseline (800KB).

**4. Versioning and mask management**

A pruned model's mask is a first-class artifact alongside the weights. Version them together. When a tenant retrains or re-prunes, the new mask + weights are atomically swapped in to avoid serving a stale mask with new weights.

**5. Gradient-free inference correctness**

At inference time, masks are applied once at model load (all pruned weights are zeroed in the loaded array). The forward pass then requires no mask logic — it's a standard dense (or sparse) matmul.

**6. Cost accounting**

Track `theoretical_flops_per_token` and `active_weights` per tenant model. Charge tenants based on FLOPs, not wall-clock time (which conflates hardware utilization with model efficiency). This incentivizes tenants to prune their models aggressively.

---

## Implementation Notes

- **sklearn** is used only to fetch the Fashion-MNIST dataset (one call to `fetch_openml`). All training, gradient computation, and evaluation uses our custom engine.
- **Random seeds** are fixed at `SEED = 42` throughout. The Pareto sweep uses seeds `{0, 1, 2}` for variance estimation.
- **Weight initialization** uses Kaiming (He) uniform: `bound = sqrt(6 / fan_in)`. This is the correct initialization for ReLU networks — it keeps variance constant through the forward pass. Xavier (Glorot) is used for tanh/sigmoid layers.
- **Numerical stability:** softmax is always computed in the shifted form `x - max(x)` to prevent overflow. The cross-entropy is computed as `log(softmax(x))` via the log-sum-exp trick to prevent underflow.