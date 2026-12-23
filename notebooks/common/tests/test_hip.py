"""Behavior tests; GPU fixtures explicitly skip without a real ROCm device.

The small HIP fixture exercises the adapter contract independently of authored
chapters. Full notebook execution separately verifies the pedagogical source.
"""

from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch

from hello_gpu.hip import HIPKernel, compile_kernel
from hello_gpu import hip
from hello_gpu.paths import artifact_root


SOURCE = r"""
__global__ void kernel(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
"""

BIAS_SOURCE = r"""
__global__ void bias_add(const float* x, const float* bias, float* out, int n, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + bias[i % cols];
}
"""

# The two-stage sum of the 2-8 lab: each block writes its partial, and the same kernel with one block sums them.
REDUCE_SOURCE = r"""
__global__ void partial_sum(const float* x, float* out, int n) {
    extern __shared__ float lds[];
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v += x[i];
    for (int d = warpSize / 2; d > 0; d /= 2) v += __shfl_down(v, d);
    if (threadIdx.x % warpSize == 0) lds[threadIdx.x / warpSize] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < blockDim.x / warpSize; ++w) v += lds[w];
        out[blockIdx.x] = v;
    }
}
"""

ATOMIC_SOURCE = r"""
__global__ void atomic_sum(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}
"""

# The three-pass softmax of the 2-9 lab: block g handles row g and calls block_max/block_sum from
# rows_f32_helpers.hip. The row loop lets a capped grid (grid_limit) cover the remaining rows.
ROWS_SOURCE = r"""
__global__ void softmax_rows(const float* x, float* out, int rows, int cols) {
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const float* row = x + r * cols;
        float m = -INFINITY, s = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, row[c]);
        m = block_max(m);
        for (int c = threadIdx.x; c < cols; c += blockDim.x) s += expf(row[c] - m);
        s = block_sum(s);
        for (int c = threadIdx.x; c < cols; c += blockDim.x) out[r * cols + c] = expf(row[c] - m) / s;
    }
}
"""

# A two-pass LayerNorm in the shape of the 2-10 lab: block g handles row g, w and b hold one value per column, and
# b is a null pointer when the caller passes none (then the kernel adds nothing, as RMSNorm has no b).
NORM_SOURCE = r"""
__global__ void layer_rows(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const float* row = x + r * cols;
        float s = 0.0f, q = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) s += row[c];
        float mean = block_sum(s) / cols;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) q += (row[c] - mean) * (row[c] - mean);
        float rstd = rsqrtf(block_sum(q) / cols + 1e-5f);
        for (int c = threadIdx.x; c < cols; c += blockDim.x)
            out[r * cols + c] = (row[c] - mean) * rstd * w[c] + (b ? b[c] : 0.0f);
    }
}
"""

# The row and column sums of the row-col-sum dungeon: group_out_f32 gives each output (a row) one block, thread_out_f32
# gives each output (a column) one thread. The outer loops let a capped grid (grid_limit) cover the remaining outputs.
ROW_SUM_SOURCE = r"""
__global__ void row_sum(const float* x, float* out, int rows, int cols) {
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        float v = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) v += x[r * cols + c];
        v = block_sum(v);
        if (threadIdx.x == 0) out[r] = v;
    }
}
"""

COL_SUM_SOURCE = r"""
__global__ void col_sum(const float* x, float* out, int rows, int cols) {
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += gridDim.x * blockDim.x) {
        float v = 0.0f;
        for (int r = 0; r < rows; ++r) v += x[r * cols + c];
        out[c] = v;
    }
}
"""

# Top-k by rounds of block_argmax, re-reading the row each round so any row length works: round t takes the largest
# (value, column) pair below the pair of round t - 1, in the order of block_argmax (larger value, then smaller column).
TOPK_SOURCE = r"""
__global__ void topk(const float* x, float* values, int64_t* indices, int rows, int cols, int k) {
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        float last = INFINITY;
        int last_at = -1;
        for (int t = 0; t < k; ++t) {
            float v = -INFINITY;
            int at = cols;
            for (int c = threadIdx.x; c < cols; c += blockDim.x) {
                float e = x[r * cols + c];
                bool below = e < last || (e == last && c > last_at);
                if (below && (e > v || (e == v && c < at))) { v = e; at = c; }
            }
            block_argmax(v, at);
            if (threadIdx.x == 0) { values[r * k + t] = v; indices[r * k + t] = at; }
            last = v;
            last_at = at;
        }
    }
}
"""

# One output per thread of an 8 x 32 tile (256 threads): the 3-7 lab's matmul_f32 contract, where BM and BN of the
# source decide the grid. A rectangular tile catches a grid with rows and columns swapped.
MATMUL_SOURCE = r"""
constexpr int BM = 8; constexpr int BN = 32;
__global__ void matmul(const float* a, const float* b, float* c, int M, int N, int K) {
    int row = blockIdx.y * BM + threadIdx.x / BN, col = blockIdx.x * BN + threadIdx.x % BN;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += a[row * K + k] * b[k * N + col];
    c[row * N + col] = acc;
}
"""

# Lanes per row = block / BM, the spmv_f32 contract of the spmv dungeon: BM rows of y per block, each row's lanes
# combine their partial sums with __shfl_xor. A row longer than its lanes, an empty row and a block that sticks out
# past the last row are all in the cases below.
SPMV_SOURCE = r"""
constexpr int BM = 8;
__global__ void spmv(const int* row_ptr, const int* col, const float* val, const float* x, float* y, int rows, int cols) {
    int g = blockDim.x / BM, row = blockIdx.x * BM + threadIdx.x / g, lane = threadIdx.x % g;
    float sum = 0.0f;
    if (row < rows)
        for (int k = row_ptr[row] + lane; k < row_ptr[row + 1]; k += g) sum += val[k] * x[col[k]];
    for (int d = g / 2; d > 0; d /= 2) sum += __shfl_xor(sum, d);
    if (lane == 0 && row < rows) y[row] = sum;
}
"""


@pytest.fixture(scope="module")
def kernels():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and a real GPU; GPU behavior was not exercised")
    return {"vector_add": compile_kernel("vector_add", SOURCE)}


@pytest.fixture
def add(kernels):
    return kernels["vector_add"]


@pytest.fixture(scope="module")
def bias_add():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and a real GPU; GPU behavior was not exercised")
    return compile_kernel("bias_add", BIAS_SOURCE, preset="bias_f32", entry="bias_add")


@pytest.fixture(scope="module")
def reduce_kernels():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and a real GPU; GPU behavior was not exercised")
    return {name: compile_kernel(name, source, preset="reduce_f32", entry=name)
            for name, source in (("partial_sum", REDUCE_SOURCE), ("atomic_sum", ATOMIC_SOURCE))}


@pytest.fixture(scope="module")
def softmax_rows():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and a real GPU; GPU behavior was not exercised")
    return compile_kernel("softmax_rows", ROWS_SOURCE, preset="rows_f32", entry="softmax_rows")


@pytest.fixture(scope="module")
def layer_rows():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and a real GPU; GPU behavior was not exercised")
    return compile_kernel("layer_rows", NORM_SOURCE, preset="norm_f32", entry="layer_rows")


@pytest.fixture(scope="module")
def axis_sums():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and a real GPU; GPU behavior was not exercised")
    return {"row_sum": compile_kernel("row_sum", ROW_SUM_SOURCE, preset="group_out_f32", entry="row_sum"),
            "col_sum": compile_kernel("col_sum", COL_SUM_SOURCE, preset="thread_out_f32", entry="col_sum")}


@pytest.fixture(scope="module")
def topk_rows():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and a real GPU; GPU behavior was not exercised")
    return compile_kernel("topk", TOPK_SOURCE, preset="topk_f32", entry="topk")


@pytest.fixture(scope="module")
def matmul_tiles():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and a real GPU; GPU behavior was not exercised")
    return compile_kernel("matmul", MATMUL_SOURCE, preset="matmul_f32", entry="matmul")


@pytest.fixture(scope="module")
def spmv_rows():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and a real GPU; GPU behavior was not exercised")
    return compile_kernel("spmv", SPMV_SOURCE, preset="spmv_f32", entry="spmv")


@pytest.mark.parametrize("shape,block,grid_limit", [((1,), 64, None), ((1, 1000), 256, None), ((1000, 1), 64, None),
                                                    ((3, 31), 64, None), ((2, 3, 333), 1024, None),
                                                    ((300, 777), 128, 7), ((64, 4097), 256, None)])
def test_out_presets_give_each_row_a_block_and_each_column_a_thread(axis_sums, shape, block, grid_limit):
    # Small integers: every order of addition gives the same FP32 sum, so both directions must match bit for bit.
    x = torch.randint(-8, 9, shape, device="cuda").float()
    rows = x.reshape(-1, shape[-1])
    out = torch.empty(rows.shape[0], device="cuda")
    assert axis_sums["row_sum"](x, out=out, block=block, grid_limit=grid_limit) is out
    torch.testing.assert_close(out, rows.sum(dim=1), rtol=0, atol=0)
    out = torch.empty(shape[-1], device="cuda")
    assert axis_sums["col_sum"](x, out=out, block=block, grid_limit=grid_limit) is out
    torch.testing.assert_close(out, rows.sum(dim=0), rtol=0, atol=0)


def test_out_presets_check_out_and_block_before_launch(axis_sums):
    x = torch.ones(4, 6, device="cuda")
    for kernel in axis_sums.values():
        with pytest.raises(RuntimeError, match="overlap"):
            kernel(x, out=x[0])
        with pytest.raises(RuntimeError, match="torch.float32"):
            kernel(x, out=torch.empty(6, device="cuda", dtype=torch.float64))
        with pytest.raises(RuntimeError, match="at least one element"):
            kernel(x, out=torch.empty(0, device="cuda"))
    with pytest.raises(RuntimeError, match="multiple of the wave size"):
        axis_sums["row_sum"](x, out=torch.empty(4, device="cuda"), block=48)
    torch.testing.assert_close(axis_sums["col_sum"](x, out=torch.empty(6, device="cuda"), block=48),
                               torch.full((6,), 4.0, device="cuda"))  # thread_out_f32 has no wave rule


@pytest.mark.parametrize("shape,k,block,grid_limit", [((1,), 1, 64, None), ((8,), 8, 64, None),
                                                      ((3, 31), 5, 64, None), ((5, 1000), 8, 256, None),
                                                      ((2, 3, 333), 8, 1024, None), ((300, 777), 3, 128, 7),
                                                      ((64, 4096), 8, 256, None)])
def test_topk_preset_gives_each_row_k_values_and_indices(topk_rows, shape, k, block, grid_limit):
    x = torch.stack([torch.randperm(shape[-1]) for _ in range(torch.Size(shape[:-1]).numel())]).reshape(shape)
    x = (x.float() - shape[-1] / 2).to("cuda")  # distinct values: the order of the k results is unambiguous
    values, indices = topk_rows(x, k, block=block, grid_limit=grid_limit)
    expected = torch.topk(x, k, dim=-1)
    torch.testing.assert_close(values, expected.values, rtol=0, atol=0)
    torch.testing.assert_close(indices, expected.indices, rtol=0, atol=0)
    torch.testing.assert_close(topk_rows.op(x, k, block=block)[1], expected.indices, rtol=0, atol=0)


def test_topk_preset_breaks_ties_toward_the_smaller_column(topk_rows):
    x = torch.tensor([[3.0, 7.0, 7.0, 1.0, 7.0, -2.0]], device="cuda")
    values, indices = topk_rows(x, 4, block=64)
    assert values.tolist() == [[7.0, 7.0, 7.0, 3.0]] and indices.tolist() == [[1, 2, 4, 0]]


def test_topk_preset_checks_outputs_and_block_before_launch(topk_rows):
    x = torch.randn(4, 6, device="cuda")
    values, indices = torch.empty(4, 2, device="cuda"), torch.empty(4, 2, device="cuda", dtype=torch.int64)
    with pytest.raises(RuntimeError, match="last dimension k = 3"):
        topk_rows(x, 3, out=(values, indices))
    with pytest.raises(RuntimeError, match="torch.int64"):
        topk_rows(x, 2, out=(values, torch.empty(4, 2, device="cuda")))
    with pytest.raises(RuntimeError, match="must not overlap"):
        topk_rows(x, 2, out=(x.view(-1)[:8].view(4, 2), indices))
    with pytest.raises(RuntimeError, match="multiple of the wave size"):
        topk_rows(x, 2, block=48)


@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (1, 1000, 1), (1000, 1, 1000), (7, 5, 3), (33, 65, 17), (64, 96, 128),
                                   (300, 4097, 31)])
def test_matmul_preset_gives_each_tile_of_out_one_block(matmul_tiles, m, k, n):
    # Small integers: every order of addition gives the same FP32 sum, so the result must match torch bit for bit.
    a = torch.randint(-4, 5, (m, k), device="cuda").float()
    b = torch.randint(-4, 5, (k, n), device="cuda").float()
    out = torch.full((m, n), float("nan"), device="cuda")
    assert matmul_tiles(a, b, out=out) is out
    torch.testing.assert_close(out, a @ b, rtol=0, atol=0)
    torch.testing.assert_close(matmul_tiles.prepare(a, b)(), a @ b, rtol=0, atol=0)
    torch.testing.assert_close(matmul_tiles.op(a, b), a @ b, rtol=0, atol=0)


def test_matmul_preset_checks_shapes_and_out_before_launch(matmul_tiles):
    a, b = torch.ones(4, 6, device="cuda"), torch.ones(6, 5, device="cuda")
    with pytest.raises(RuntimeError, match="out must be M x N = 4 x 5"):
        matmul_tiles(a, b, out=torch.empty(5, 4, device="cuda"))
    with pytest.raises(RuntimeError, match="must not overlap"):
        matmul_tiles(a, b, out=a.view(-1)[:20].view(4, 5))
    with pytest.raises(RuntimeError, match="torch.float32"):
        matmul_tiles(a, b, out=torch.empty(4, 5, device="cuda", dtype=torch.float64))


@pytest.mark.parametrize("rows,cols,block", [(1, 1, 32), (1, 5000, 256), (1000, 3, 64), (33, 65, 128), (777, 1000, 256),
                                             (100000, 7, 32)])
def test_spmv_preset_gives_each_group_of_rows_one_block(spmv_rows, rows, cols, block):
    # Small integers: every order of addition gives the same FP32 sum, so y must match torch bit for bit. Row 0 is
    # dense (longer than its lanes); most other rows keep a few entries, some none.
    a = torch.randint(-4, 5, (rows, cols), device="cuda").float()
    a[1:][torch.rand(rows - 1, cols, device="cuda") < 0.9] = 0.0
    s = a.to_sparse_csr()
    row_ptr, col, val = s.crow_indices().int(), s.col_indices().int(), s.values()
    x = torch.randint(-4, 5, (cols,), device="cuda").float()
    out = torch.full((rows,), float("nan"), device="cuda")
    assert spmv_rows(row_ptr, col, val, x, out=out, block=block) is out
    torch.testing.assert_close(out, a @ x, rtol=0, atol=0)
    torch.testing.assert_close(spmv_rows.prepare(row_ptr, col, val, x, block=block)(), a @ x, rtol=0, atol=0)
    torch.testing.assert_close(spmv_rows.op(row_ptr, col, val, x, block=block), a @ x, rtol=0, atol=0)


def test_spmv_preset_checks_out_and_block_before_launch(spmv_rows):
    row_ptr = torch.tensor([0, 2, 3], dtype=torch.int32, device="cuda")
    col = torch.tensor([0, 2, 1], dtype=torch.int32, device="cuda")
    val, x = torch.ones(3, device="cuda"), torch.ones(3, device="cuda")
    with pytest.raises(RuntimeError, match="out must be one-dimensional with rows = 2 values"):
        spmv_rows(row_ptr, col, val, x, out=torch.empty(3, device="cuda"))
    with pytest.raises(RuntimeError, match="must not overlap"):
        spmv_rows(row_ptr, col, val, x, out=x[:2])
    with pytest.raises(RuntimeError, match="multiple of the wave size"):
        spmv_rows(row_ptr, col, val, x, block=48)


@pytest.mark.parametrize("shape,block,grid_limit", [((1,), 64, None), ((3, 31), 64, None), ((5, 1000), 256, None),
                                                    ((2, 3, 333), 1024, None), ((300, 777), 128, 7),
                                                    ((64, 4096), 256, None)])
@pytest.mark.parametrize("with_b", [True, False])
def test_norm_preset_gives_each_row_one_block_with_its_columns(layer_rows, shape, block, grid_limit, with_b):
    # Every wave must get the combined mean and variance, and column c must use w[c] and b[c] (none: b is null).
    x = torch.randn(shape, device="cuda")
    w, b = torch.randn(shape[-1], device="cuda"), torch.randn(shape[-1], device="cuda") if with_b else None
    expected = torch.nn.functional.layer_norm(x, (shape[-1],), w, b, 1e-5)
    torch.testing.assert_close(layer_rows(x, w, b, block=block, grid_limit=grid_limit), expected)
    torch.testing.assert_close(layer_rows.op(x, w, b, block=block), expected)


def test_norm_preset_checks_columns_and_out_before_launch(layer_rows):
    x, w, b = torch.randn(4, 6, device="cuda"), torch.randn(6, device="cuda"), torch.randn(6, device="cuda")
    with pytest.raises(ValueError, match="one value per column"):
        layer_rows(x, torch.randn(5, device="cuda"), b)
    with pytest.raises(RuntimeError, match="same shape as x"):
        layer_rows(x, w, b, out=torch.empty(24, device="cuda"))
    storage = torch.randn(30, device="cuda")  # out is floats 1–24 of storage; a column at floats 24–29 touches it
    for columns in ((storage[24:], b), (w, storage[24:])):
        with pytest.raises(RuntimeError, match="overlap"):
            layer_rows(x, *columns, out=storage[1:25].view(4, 6))
    with pytest.raises(RuntimeError, match="overlap"):
        layer_rows(x, w, b, out=x)
    with pytest.raises(RuntimeError, match="multiple of the wave size"):
        layer_rows(x, w, b, block=48)


@pytest.mark.parametrize("shape,block,grid_limit", [((1,), 64, None), ((3, 31), 64, None), ((5, 1000), 256, None),
                                                    ((2, 3, 333), 1024, None), ((300, 777), 128, 7),
                                                    ((64, 4096), 256, None)])
def test_rows_preset_gives_each_row_one_block(softmax_rows, shape, block, grid_limit):
    # Rows shifted by +1000, 0 and -1000: exp overflows or underflows unless the row maximum is subtracted,
    # and the maximum and the sum are only right when every wave of the block got the combined values.
    x = torch.randn(shape, device="cuda")
    x += 1000.0 * (1 - torch.arange(x.numel() // shape[-1], device="cuda") % 3).reshape(*shape[:-1], 1)
    torch.testing.assert_close(softmax_rows(x, block=block, grid_limit=grid_limit), torch.softmax(x, dim=-1))


def test_rows_preset_checks_out_and_block_before_launch(softmax_rows):
    x = torch.randn(4, 6, device="cuda")
    with pytest.raises(RuntimeError, match="same shape as x"):
        softmax_rows(x, out=torch.empty(24, device="cuda"))
    with pytest.raises(RuntimeError, match="overlap"):
        softmax_rows(x, out=x)
    with pytest.raises(RuntimeError, match="multiple of the wave size"):
        softmax_rows(x, block=48)


@pytest.mark.parametrize("n,block,groups", [(1, 256, None), (1000, 256, None), (1000, 256, 2), (4097, 64, 3),
                                            (1 << 20, 256, 64), ((1 << 20) + 3, 1024, None)])
def test_reduce_preset_sums_in_two_stages(reduce_kernels, n, block, groups):
    # Small integers: every order of addition gives the same FP32 sum, so the result must match bit for bit.
    x = torch.randint(-8, 9, (n,), device="cuda").float()
    partials = reduce_kernels["partial_sum"](x, block=block, grid_limit=groups)
    assert partials.numel() == min(-(-n // block), groups or n)
    total = reduce_kernels["partial_sum"](partials, block=block, grid_limit=1)
    torch.testing.assert_close(total, x.sum().reshape(1), rtol=0, atol=0)


def test_reduce_preset_starts_atomic_kernels_from_zero(reduce_kernels):
    x = torch.randint(-8, 9, (5000,), device="cuda").float()
    for _ in range(2):  # a fresh zero-filled out on every call
        torch.testing.assert_close(reduce_kernels["atomic_sum"](x)[0], x.sum(), rtol=0, atol=0)


def test_reduce_preset_checks_out_before_launch(reduce_kernels):
    x = torch.ones(1000, device="cuda")
    with pytest.raises(RuntimeError, match="one element per block"):
        reduce_kernels["partial_sum"](x, out=torch.empty(3, device="cuda"))
    with pytest.raises(RuntimeError, match="overlap"):
        reduce_kernels["partial_sum"](x, out=x[:4])


@pytest.mark.parametrize("shape,block", [((1,), 1), ((3, 17), 64), ((2, 3, 5), 256), ((7, 333), 128),
                                         ((5, 1), 256), ((0, 4), 256)])
def test_bias_preset_adds_bias_along_the_last_dimension(bias_add, shape, block):
    x = torch.randn(shape, device="cuda")
    bias = torch.randn(shape[-1], device="cuda")
    torch.testing.assert_close(bias_add(x, bias, block=block), x + bias, rtol=0, atol=0)


def test_bias_preset_checks_bias_and_out_before_launch(bias_add):
    x = torch.randn(4, 6, device="cuda")
    with pytest.raises(ValueError, match="x.size"):
        bias_add(x, torch.randn(5, device="cuda"))
    with pytest.raises((ValueError, RuntimeError), match="same shape as x"):
        bias_add(x, torch.randn(6, device="cuda"), out=torch.empty(24, device="cuda"))


@pytest.mark.parametrize(
    "size,block", [(0, 256), (1, 1), (257, 64), (4097, 256), (131073, 512)]
)
def test_tail_lengths_and_blocks(add, size, block):
    a = torch.randn(size, device="cuda")
    b = torch.randn_like(a)
    result = add(a, b, block=block)
    assert result.shape == a.shape
    assert result.dtype == a.dtype
    assert result.device == a.device
    torch.testing.assert_close(result, a + b, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(), (3, 17), (2, 3, 5)])
def test_dense_shapes_are_preserved(add, shape):
    a = torch.randn(shape, device="cuda")
    b = torch.randn_like(a)
    torch.testing.assert_close(add(a, b), a + b, rtol=0, atol=0)


def test_storage_offsets_and_preallocated_output(add):
    # Different, deliberately unaligned offsets must not trigger hidden copies.
    a_storage = torch.randn(4102, device="cuda")
    b_storage = torch.randn(4102, device="cuda")
    output_storage = torch.full((4102,), -123.0, device="cuda")
    a, b, out = a_storage[1:4098], b_storage[2:4099], output_storage[3:4100]
    assert a.is_contiguous() and b.is_contiguous() and out.is_contiguous()
    assert a.storage_offset() == 1 and b.storage_offset() == 2
    pointer = out.data_ptr()
    for _ in range(2):
        result = add(a, b, out=out, block=64)
        assert result.data_ptr() == pointer
        torch.testing.assert_close(result, a + b, rtol=0, atol=0)
    torch.testing.assert_close(output_storage[:3], torch.full_like(output_storage[:3], -123.0))
    torch.testing.assert_close(output_storage[4100:], torch.full_like(output_storage[4100:], -123.0))


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("cpu", "ROCm GPU Tensor"),
        ("fp16", "float32"),
        ("noncontiguous", "contiguous"),
        ("mismatch", "same shape"),
        ("grad", "forward-only"),
    ],
)
def test_invalid_inputs_are_rejected(kernels, kind, expected):
    add = kernels["vector_add"]
    a = torch.randn((3, 5), device="cuda")
    b = torch.randn_like(a)
    if kind == "cpu":
        a = a.cpu()
    elif kind == "fp16":
        a = a.half()
    elif kind == "noncontiguous":
        a, b = a.t(), b.t()
    elif kind == "mismatch":
        b = b.reshape(15)
    elif kind == "grad":
        a.requires_grad_(True)
    with pytest.raises((ValueError, RuntimeError), match=expected):
        add(a, b)


@pytest.mark.parametrize("kind", ["same_a", "same_b", "partial", "shape", "fp16", "cpu", "grad"])
def test_output_validation(kernels, kind):
    storage = torch.randn(40, device="cuda")
    a, b = storage[:16], torch.randn(16, device="cuda")
    if kind == "same_a":
        out, expected = a, "overlap"
    elif kind == "same_b":
        out, expected = b, "overlap"
    elif kind == "partial":
        out, expected = storage[8:24], "overlap"
    elif kind == "shape":
        out, expected = torch.empty((4, 4), device="cuda"), "same shape"
    elif kind == "fp16":
        out, expected = torch.empty_like(a, dtype=torch.float16), "float32"
    elif kind == "cpu":
        out, expected = torch.empty_like(a, device="cpu"), "ROCm GPU Tensor"
    else:
        out, expected = torch.empty_like(a, requires_grad=True), "forward-only"
    with pytest.raises((ValueError, RuntimeError), match=expected):
        kernels["vector_add"](a, b, out=out)


@pytest.mark.parametrize("block", [0, -1, 2**31 - 1, 1.5, True])
def test_invalid_block_is_rejected(kernels, block):
    a = torch.ones(16, device="cuda")
    with pytest.raises((TypeError, ValueError, RuntimeError), match="block"):
        kernels["vector_add"](a, a, block=block)


def test_repeated_source_and_edited_source_have_separate_callable_and_torch_ops(kernels):
    original = kernels["vector_add"]
    repeated = compile_kernel("vector_add", original.source)
    assert repeated.cache_hit
    assert repeated.build_id == original.build_id
    assert repeated.module is original.module
    assert repeated.op is original.op
    assert original.op is getattr(getattr(torch.ops, original.module_name), "binary_f32").default

    edited_source, count = re.subn(r"a\[i\]\s*\+\s*b\[i\]", "a[i] - b[i]", original.source)
    assert count == 1, "Update this test if the notebook's baseline expression changes"
    edited = compile_kernel("vector_add", edited_source)
    assert edited.build_id != original.build_id
    assert edited.module is not original.module
    assert edited.op is not original.op
    assert edited.op._schema.name != original.op._schema.name

    a = torch.arange(257, device="cuda", dtype=torch.float32)
    b = torch.full_like(a, 3.0)
    for function in (original, repeated, original.op, repeated.op):
        torch.testing.assert_close(function(a, b, block=64), a + b, rtol=0, atol=0)
    for function in (edited, edited.op):
        torch.testing.assert_close(function(a, b, block=64), a - b, rtol=0, atol=0)


@pytest.mark.parametrize("entry", ["callable", "torch_ops", "prepared"])
def test_nondefault_stream_obeys_producer_and_consumer_dependencies(kernels, entry):
    add = kernels["vector_add"]
    operation = add.op if entry == "torch_ops" else add
    # Warm up custom-op registration and dispatch before creating the race window.
    warm = torch.ones(16, device="cuda")
    operation(warm, warm)
    default = torch.cuda.current_stream()
    side = torch.cuda.Stream()

    def chain(force_wrong_stream):
        a = torch.zeros(4097, device="cuda")
        b = torch.ones_like(a)
        prepared = add.prepare(a, b) if entry == "prepared" else None
        run = prepared if prepared is not None else lambda: operation(a, b)
        default.synchronize()  # Only setup; never synchronize globally inside the chain.
        producer_ready = torch.cuda.Event()
        consumer_done = torch.cuda.Event()
        with torch.cuda.stream(side):
            # A one-block GPU delay leaves other compute units free for a wrongly
            # default-stream launch. The negative control below verifies the window.
            torch.cuda._sleep(200_000_000)
            a.fill_(9.0)
            producer_ready.record()
            if force_wrong_stream:
                with torch.cuda.stream(default):
                    result = run()
                    wrong_done = torch.cuda.Event()
                    wrong_done.record()
                wrong_done.synchronize()
                race_exposed = not producer_ready.query()
            else:
                result = run()
                race_exposed = None
            observed = result.clone()  # A consumer on the same non-default stream.
            consumer_done.record()
        consumer_done.synchronize()
        return observed.cpu(), race_exposed

    wrong, race_exposed = chain(force_wrong_stream=True)
    assert race_exposed, "GPU delay did not expose a race; the stream test would be inconclusive"
    torch.testing.assert_close(wrong, torch.ones_like(wrong), rtol=0, atol=0)
    correct, _ = chain(force_wrong_stream=False)
    torch.testing.assert_close(correct, torch.full_like(correct, 10.0), rtol=0, atol=0)


def test_compiler_error_reports_kernel_location_and_allows_recovery(kernels):
    source = kernels["vector_add"].source
    broken = source + "\nthis is deliberately invalid HIP syntax;\n"
    with pytest.raises(RuntimeError) as captured:
        compile_kernel("recovery_demo", broken)
    diagnostic = str(captured.value)
    assert "HIP compilation failed" in diagnostic
    assert "notebook_kernel.hip" in diagnostic
    match = re.search(r"Full output: (.+build\.log)", diagnostic)
    assert match, diagnostic
    log = Path(match.group(1))
    assert log.is_file()
    assert "error:" in log.read_text().lower()

    # Use fresh valid source so this exercises a build after failure, not only
    # retrieving an already loaded module. Reusing the display name is intentional.
    recovered = compile_kernel("recovery_demo", source + "\n// Recovered after compiler error.\n")
    a = torch.arange(17, dtype=torch.float32, device="cuda")
    torch.testing.assert_close(recovered(a, a), a + a, rtol=0, atol=0)



def test_preparation_is_lazy_reuses_output_and_reads_updated_inputs(add):
    a = torch.arange(257, dtype=torch.float32, device="cuda")
    b = torch.full_like(a, 3.0)
    out = torch.full_like(a, -123.0)
    run = add.prepare(a, b, block=64, out=out)
    torch.testing.assert_close(out, torch.full_like(a, -123.0), rtol=0, atol=0)
    for delta in (0.0, 2.0):
        a.add_(delta)
        result = run()
        assert result.data_ptr() == out.data_ptr()
        torch.testing.assert_close(result, a + b, rtol=0, atol=0)


def test_prepared_call_rechecks_metadata_after_resize(add):
    a = torch.ones(16, device="cuda")
    b, out = torch.ones_like(a), torch.empty_like(a)
    run = add.prepare(a, b, out=out)
    out.resize_(8)
    with pytest.raises(RuntimeError, match="same shape"):
        run()


def test_preparation_rejects_invalid_output_without_running(add):
    a = torch.ones(16, device="cuda")
    with pytest.raises(RuntimeError, match="overlap"):
        add.prepare(a, a, out=a)
    torch.testing.assert_close(a, torch.ones_like(a), rtol=0, atol=0)


def test_compile_path_and_named_entry(add, tmp_path):
    source = tmp_path / "addition.hip"
    source.write_text(SOURCE)
    compiled = compile_kernel("from_file", source)
    assert compiled.module is add.module
    renamed = compile_kernel("vector_add", SOURCE.replace("void kernel(", "void vector_add("), entry="vector_add")
    a = torch.arange(257, dtype=torch.float32, device="cuda")
    torch.testing.assert_close(renamed(a, a), a + a, rtol=0, atol=0)


@pytest.mark.parametrize("option,value,expected", [
    ("name", "for", "identifier"),
    ("name", "bad-name", "identifier"),
    ("entry", "x); injected();", "identifier"),
    ("preset", "automatic", "binary_f32"),
    ("source", "", "empty"),
])
def test_compile_contract_errors_do_not_require_gpu(option, value, expected):
    options = {"name": "add", "source": SOURCE}
    options[option] = value
    with pytest.raises(ValueError, match=expected):
        compile_kernel(**options)


def test_matmul_preset_takes_no_grid_limit_at_compile_time():
    # The tiles decide a matmul_f32 grid; a cap would leave tiles of out unwritten. Rejected before any compiler runs.
    with pytest.raises(ValueError, match="--grid-limit is not supported"):
        compile_kernel("matmul", MATMUL_SOURCE, preset="matmul_f32", entry="matmul", grid_limit=4)


@pytest.mark.parametrize("entry", ["call", "prepare"])
def test_cpu_input_is_rejected_before_output_allocation(entry, monkeypatch, tmp_path):
    # A fake module must never be accessed: contract rejection precedes dispatch.
    kernel = HIPKernel("uncompiled", SOURCE, object(), "test", tmp_path, 0.0, False)
    operation = kernel if entry == "call" else kernel.prepare
    def must_not_allocate(*args, **kwargs):
        raise AssertionError("invalid inputs allocated an output")
    monkeypatch.setattr(torch, "empty_like", must_not_allocate)
    with pytest.raises(ValueError, match="ROCm GPU Tensor"):
        operation(torch.ones(3), torch.ones(3))


class _GpuLooking(torch.Tensor):
    """A CPU tensor that reports a GPU device, so the Python checks after the device check run without a GPU."""

    @property
    def device(self):
        return torch.device("cuda")


@pytest.mark.parametrize("entry", ["call", "prepare"])
@pytest.mark.parametrize("x_shape,bias_shape,expected", [
    ((3, 5), (4,), r"x\.size\(-1\) = 5"),  # one bias value short: the kernel would read past the bias
    ((3, 5), (1, 5), "one-dimensional"),
    ((), (1,), "at least one dimension"),
])
def test_bias_preset_rejects_a_bias_that_does_not_fit_the_last_dimension(entry, x_shape, bias_shape, expected,
                                                                        monkeypatch, tmp_path):
    kernel = HIPKernel("uncompiled", BIAS_SOURCE, object(), "test", tmp_path, 0.0, False, {"preset": "bias_f32"})
    operation = kernel if entry == "call" else kernel.prepare
    def must_not_allocate(*args, **kwargs):
        raise AssertionError("invalid inputs allocated an output")
    monkeypatch.setattr(torch, "empty_like", must_not_allocate)
    x, bias = (torch.Tensor._make_subclass(_GpuLooking, torch.ones(shape)) for shape in (x_shape, bias_shape))
    with pytest.raises(ValueError, match=expected):
        operation(x, bias)


def _gpu_looking(n):
    return torch.Tensor._make_subclass(_GpuLooking, torch.ones(n))


def _gpu_looking_half(n):
    return torch.Tensor._make_subclass(_GpuLooking, torch.ones(n, dtype=torch.float16))


def _gpu_looking_int8(n):
    return torch.Tensor._make_subclass(_GpuLooking, torch.ones(n, dtype=torch.int8))


def _gpu_looking_ints(values):
    """int32 values that report a GPU device: CSR row pointers and column indices for spmv_f32."""
    return torch.Tensor._make_subclass(_GpuLooking, torch.tensor(values, dtype=torch.int32))


def _csr(row_ptr=(0, 2, 2, 3), col=(0, 2, 1)):
    """A 3 x 3 CSR matrix (the middle row is empty) and x: the spmv_f32 inputs, all GPU-looking."""
    return _gpu_looking_ints(row_ptr), _gpu_looking_ints(col), _gpu_looking(len(col)), _gpu_looking(3)


@pytest.mark.parametrize("entry", ["call", "prepare"])
@pytest.mark.parametrize("preset,args,options,error,expected", [
    ("reduce_f32", lambda: (_gpu_looking(0),), {}, ValueError, "must not be empty"),
    ("reduce_f32", lambda: (torch.ones(4),), {}, ValueError, "ROCm GPU Tensor"),
    ("reduce_f32", lambda: (_gpu_looking(4), _gpu_looking(4)), {}, TypeError, r"one input: call partial_sum\(x\)"),
    ("reduce_f32", lambda: (_gpu_looking(4),), {"block": 0}, ValueError, "block"),
    ("binary_f32", lambda: (_gpu_looking(4),), {}, TypeError, r"two inputs: call partial_sum\(a, b\)"),
    ("binary_f32", lambda: (_gpu_looking(4),) * 3, {}, TypeError, r"two inputs: call partial_sum\(a, b\)"),
    ("bias_f32", lambda: (_gpu_looking(4),), {}, TypeError, r"two inputs: call partial_sum\(x, bias\)"),
    ("rows_f32", lambda: (_gpu_looking(0),), {}, ValueError, "at least one dimension and one element"),
    ("rows_f32", lambda: (torch.Tensor._make_subclass(_GpuLooking, torch.ones(())),), {}, ValueError,
     "at least one dimension"),
    ("rows_f32", lambda: (torch.ones(4),), {}, ValueError, "ROCm GPU Tensor"),
    ("rows_f32", lambda: (_gpu_looking(4), _gpu_looking(4)), {}, TypeError, r"one input: call partial_sum\(x\)"),
    ("rows_f32", lambda: (_gpu_looking(4),), {"block": 0}, ValueError, "block"),
    ("rows_f32", lambda: (_gpu_looking(4), None, _gpu_looking(4)), {}, TypeError, "one input"),
    ("norm_f32", lambda: (_gpu_looking((2, 4)),), {}, TypeError,
     r"x, w and an optional b: call partial_sum\(x, w\) or partial_sum\(x, w, b\)"),
    ("norm_f32", lambda: (torch.ones(2, 4), _gpu_looking(4)), {}, ValueError, "ROCm GPU Tensor"),
    ("norm_f32", lambda: (_gpu_looking((2, 4)), _gpu_looking(4), torch.ones(4)), {}, ValueError, "ROCm GPU Tensor"),
    ("norm_f32", lambda: (_gpu_looking(0), _gpu_looking(0)), {}, ValueError, "at least one dimension and one element"),
    # one weight short: the kernel would read past w
    ("norm_f32", lambda: (_gpu_looking((2, 4)), _gpu_looking(3)), {}, ValueError,
     r"w must be one-dimensional with x\.size\(-1\) = 4 elements"),
    ("norm_f32", lambda: (_gpu_looking((2, 4)), _gpu_looking(4), _gpu_looking((1, 4))), {}, ValueError,
     "b must be one-dimensional"),
    ("norm_f32", lambda: (_gpu_looking((2, 4)), _gpu_looking(4), [0.0] * 4), {}, TypeError, "b must be a torch.Tensor"),
    ("norm_f32", lambda: (_gpu_looking((2, 4)), _gpu_looking(4)), {"block": 0}, ValueError, "block"),
    ("group_out_f32", lambda: (_gpu_looking((2, 4)),), {}, TypeError, r"need out=: each element of out gets one block"),
    ("thread_out_f32", lambda: (_gpu_looking((2, 4)),), {}, TypeError, "each element of out gets one thread"),
    ("thread_out_f32", lambda: (_gpu_looking((2, 4)),), {"out": [0.0] * 4}, TypeError, "out must be a torch.Tensor"),
    ("group_out_f32", lambda: (_gpu_looking(0),), {"out": _gpu_looking(1)}, ValueError,
     "at least one dimension and one element"),
    ("thread_out_f32", lambda: (torch.ones(2, 4),), {"out": _gpu_looking(4)}, ValueError, "ROCm GPU Tensor"),
    ("group_out_f32", lambda: (_gpu_looking((2, 4)), _gpu_looking(2)), {}, TypeError,
     r"one input: call partial_sum\(x\)"),
    ("thread_out_f32", lambda: (_gpu_looking((2, 4)),), {"out": _gpu_looking(4), "block": 0}, ValueError, "block"),
    ("topk_f32", lambda: (_gpu_looking((2, 4)),), {}, TypeError, r"x and k: call partial_sum\(x, k\)"),
    ("topk_f32", lambda: (_gpu_looking((2, 4)), 2, _gpu_looking(4)), {}, TypeError, "x and k"),
    ("topk_f32", lambda: (_gpu_looking((2, 4)), 5), {}, ValueError, r"between 1 and x\.size\(-1\) = 4, got 5"),
    ("topk_f32", lambda: (_gpu_looking((2, 4)), 0), {}, ValueError, "between 1"),
    ("topk_f32", lambda: (_gpu_looking((2, 4)), 2.0), {}, TypeError, "k must be an int, got float"),
    ("topk_f32", lambda: (_gpu_looking((2, 4)), True), {}, TypeError, "k must be an int, got bool"),
    ("topk_f32", lambda: (_gpu_looking((2, 4)), _gpu_looking(1)), {}, TypeError, "k must be an int"),
    ("topk_f32", lambda: (torch.ones(2, 4), 2), {}, ValueError, "ROCm GPU Tensor"),
    ("topk_f32", lambda: (_gpu_looking(0), 1), {}, ValueError, "at least one dimension and one element"),
    ("topk_f32", lambda: (_gpu_looking((2, 4)), 2), {"out": _gpu_looking((2, 2))}, TypeError,
     r"\(values, indices\) pair"),
    ("topk_f32", lambda: (_gpu_looking((2, 4)), 2), {"block": 0}, ValueError, "block"),
    ("matmul_f32", lambda: (_gpu_looking((2, 3)),), {}, TypeError, r"two inputs: call partial_sum\(a, b\)"),
    ("matmul_f32", lambda: (_gpu_looking((2, 3)), _gpu_looking((4, 5))), {}, ValueError, "b must have K = 3 rows"),
    ("matmul_f32", lambda: (_gpu_looking(3), _gpu_looking((3, 5))), {}, ValueError, "must be matrices"),
    ("matmul_f32", lambda: (_gpu_looking((2, 3)), _gpu_looking((3, 5, 1))), {}, ValueError, "must be matrices"),
    ("matmul_f32", lambda: (_gpu_looking((0, 3)), _gpu_looking((3, 5))), {}, ValueError, "at least 1"),
    ("matmul_f32", lambda: (torch.ones(2, 3), _gpu_looking((3, 5))), {}, ValueError, "ROCm GPU Tensor"),
    ("matmul_f32", lambda: (_gpu_looking((2, 3)), _gpu_looking((3, 5))), {"grid_limit": 4}, ValueError,
     "grid_limit is not supported"),
    ("matmul_f32", lambda: (_gpu_looking((2, 3)), _gpu_looking((3, 5))), {"block": 0}, ValueError, "block"),
    ("matmul_f32", lambda: (_gpu_looking((2, 3)), _gpu_looking((3, 5))), {"out": [0.0] * 10}, TypeError,
     "out must be a torch.Tensor"),
    # matmul_f16 takes FP16 matrices only: FP32 ones would be read as twice as many half-precision values
    ("matmul_f16", lambda: (_gpu_looking((2, 3)), _gpu_looking((3, 5))), {}, ValueError, "dtype torch.float16"),
    ("matmul_f16", lambda: (_gpu_looking_half((2, 3)), _gpu_looking_half((4, 5))), {}, ValueError,
     "b must have K = 3 rows"),
    ("matmul_f16", lambda: (_gpu_looking_half((2, 3)), _gpu_looking_half((3, 5))), {"grid_limit": 4}, ValueError,
     "grid_limit is not supported"),
    # matmul_f16 reads two inputs: a fourth one belongs to qmatmul_i8 only
    ("matmul_f16", lambda: (_gpu_looking_half((2, 3)), _gpu_looking_half((3, 5)), None, _gpu_looking(2)), {}, TypeError,
     r"two inputs: call partial_sum\(a, b\)"),
    # conv3x3_f16 reads channels-last FP16 images x (N, H, W, C) and 3 x 3 filters w (K, 3, 3, C) with the same C
    ("conv3x3_f16", lambda: (_gpu_looking_half((1, 4, 4, 8)),), {}, TypeError, r"two inputs: call partial_sum\(x, w\)"),
    ("conv3x3_f16", lambda: (_gpu_looking((1, 4, 4, 8)), _gpu_looking((2, 3, 3, 8))), {}, ValueError,
     "dtype torch.float16"),
    ("conv3x3_f16", lambda: (_gpu_looking_half((4, 4, 8)), _gpu_looking_half((2, 3, 3, 8))), {}, ValueError,
     r"x must be \(N, H, W, C\)"),
    # 5 x 5 filters or a filter with another channel count would be read past their end
    ("conv3x3_f16", lambda: (_gpu_looking_half((1, 4, 4, 8)), _gpu_looking_half((2, 5, 5, 8))), {}, ValueError,
     r"w must be \(K, 3, 3, C\) with the C = 8 channels of x"),
    ("conv3x3_f16", lambda: (_gpu_looking_half((1, 4, 4, 8)), _gpu_looking_half((2, 3, 3, 4))), {}, ValueError,
     "C = 8 channels"),
    ("conv3x3_f16", lambda: (_gpu_looking_half((0, 4, 4, 8)), _gpu_looking_half((2, 3, 3, 8))), {}, ValueError,
     "at least 1"),
    ("conv3x3_f16", lambda: (_gpu_looking_half((1, 4, 4, 8)), _gpu_looking_half((2, 3, 3, 8))), {"grid_limit": 4},
     ValueError, "grid_limit is not supported"),
    ("conv3x3_f16", lambda: (_gpu_looking_half((1, 4, 4, 8)), _gpu_looking_half((2, 3, 3, 8))), {"block": 0},
     ValueError, "block"),
    # qmatmul_i8 reads int8 a (M x K) and b (N x K) with K a multiple of 16, and FP32 scales sa (M) and sb (N)
    ("qmatmul_i8", lambda: (_gpu_looking_int8((2, 16)), _gpu_looking_int8((3, 16)), _gpu_looking(2)), {}, TypeError,
     r"read a, b, sa and sb: call partial_sum\(a, b, sa, sb\)"),
    ("qmatmul_i8", lambda: (_gpu_looking_half((2, 16)), _gpu_looking_int8((3, 16)), _gpu_looking(2), _gpu_looking(3)),
     {}, ValueError, "a must be a ROCm GPU Tensor with dtype torch.int8"),
    ("qmatmul_i8", lambda: (_gpu_looking_int8((2, 16)), _gpu_looking_int8((3, 16)), _gpu_looking_half(2),
                            _gpu_looking(3)), {}, ValueError, "sa must be a ROCm GPU Tensor with dtype torch.float32"),
    # b is N x K like nn.Linear's weight: a K x N b would be read with the wrong stride
    ("qmatmul_i8", lambda: (_gpu_looking_int8((2, 16)), _gpu_looking_int8((16, 3)), _gpu_looking(2), _gpu_looking(3)),
     {}, ValueError, "b must be N x K with K = 16 columns"),
    ("qmatmul_i8", lambda: (_gpu_looking_int8((2, 20)), _gpu_looking_int8((3, 20)), _gpu_looking(2), _gpu_looking(3)),
     {}, ValueError, "K must be a multiple of 16, got K = 20"),
    ("qmatmul_i8", lambda: (_gpu_looking_int8((2, 16)), _gpu_looking_int8((3, 16)), _gpu_looking(3), _gpu_looking(3)),
     {}, ValueError, "sa must be one-dimensional with M = 2 values"),
    ("qmatmul_i8", lambda: (_gpu_looking_int8((2, 16)), _gpu_looking_int8((3, 16)), _gpu_looking(2),
                            _gpu_looking((1, 3))), {}, ValueError, "sb must be one-dimensional with N = 3 values"),
    ("qmatmul_i8", lambda: (_gpu_looking_int8((0, 16)), _gpu_looking_int8((3, 16)), _gpu_looking(0), _gpu_looking(3)),
     {}, ValueError, "at least 1"),
    ("qmatmul_i8", lambda: (_gpu_looking_int8((2, 16)), _gpu_looking_int8((3, 16)), _gpu_looking(2), _gpu_looking(3)),
     {"grid_limit": 4}, ValueError, "grid_limit is not supported"),
    ("qmatmul_i8", lambda: (_gpu_looking_int8((2, 16)), _gpu_looking_int8((3, 16)), _gpu_looking(2), _gpu_looking(3)),
     {"out": [0.0] * 6}, TypeError, "out must be a torch.Tensor"),
    # attention_f16 reads q, k and v, FP16, with the same heads and head dimension; k and v with the same keys
    ("attention_f16", lambda: (_gpu_looking_half((2, 4, 8)), _gpu_looking_half((2, 5, 8))), {}, TypeError,
     r"read q, k and v: call partial_sum\(q, k, v\)"),
    ("attention_f16", lambda: (_gpu_looking((2, 4, 8)), _gpu_looking((2, 5, 8)), _gpu_looking((2, 5, 8))), {},
     ValueError, "dtype torch.float16"),
    ("attention_f16", lambda: (_gpu_looking_half((2, 4, 8)), _gpu_looking_half((3, 5, 8)), _gpu_looking_half((3, 5, 8))),
     {}, ValueError, "same leading dimensions"),
    ("attention_f16", lambda: (_gpu_looking_half((2, 4, 8)), _gpu_looking_half((2, 5, 16)),
                               _gpu_looking_half((2, 5, 16))), {}, ValueError, "same last dimension D"),
    ("attention_f16", lambda: (_gpu_looking_half((2, 4, 8)), _gpu_looking_half((2, 5, 8)), _gpu_looking_half((2, 6, 8))),
     {}, ValueError, "same number of keys L"),
    ("attention_f16", lambda: (_gpu_looking_half(8), _gpu_looking_half(8), _gpu_looking_half(8)), {}, ValueError,
     "at least 2"),
    ("attention_f16", lambda: (_gpu_looking_half((2, 0, 8)), _gpu_looking_half((2, 5, 8)), _gpu_looking_half((2, 5, 8))),
     {}, ValueError, "at least 1"),
    ("attention_f16", lambda: (_gpu_looking_half((4, 8)), _gpu_looking_half((5, 8)), _gpu_looking_half((5, 8))),
     {"grid_limit": 4}, ValueError, "grid_limit is not supported"),
    ("attention_f16", lambda: (_gpu_looking_half((4, 8)), _gpu_looking_half((5, 8)), _gpu_looking_half((5, 8))),
     {"block": 0}, ValueError, "block"),
    ("attention_f16", lambda: (_gpu_looking_half((4, 8)), _gpu_looking_half((5, 8)), _gpu_looking_half((5, 8))),
     {"out": [0.0] * 32}, TypeError, "out must be a torch.Tensor"),
    # spmv_f32 reads a CSR matrix (int32 row_ptr and col, FP32 val) and an FP32 x; the contents are checked too, so a
    # wrong CSR never makes the kernel read past col, val or x
    ("spmv_f32", lambda: _csr()[:3], {}, TypeError,
     r"read row_ptr, col, val and x: call partial_sum\(row_ptr, col, val, x\)"),
    ("spmv_f32", lambda: (_gpu_looking(4), *_csr()[1:]), {}, ValueError,
     "row_ptr must be a ROCm GPU Tensor with dtype torch.int32"),
    ("spmv_f32", lambda: (_csr()[0], _gpu_looking_int8(3), *_csr()[2:]), {}, ValueError,
     "col must be a ROCm GPU Tensor with dtype torch.int32"),
    ("spmv_f32", lambda: (*_csr()[:2], _gpu_looking(4), _gpu_looking(3)), {}, ValueError,
     "col and val must be one-dimensional with one value per stored entry"),
    ("spmv_f32", lambda: (_gpu_looking_ints([0]), *_csr()[1:]), {}, ValueError, "at least 2 \\(one row\\)"),
    ("spmv_f32", lambda: (*_csr()[:3], _gpu_looking((1, 3))), {}, ValueError, "x must be one-dimensional"),
    # the last row pointer is not nnz: the kernel would read past col and val
    ("spmv_f32", lambda: _csr(row_ptr=(0, 2, 2, 4)), {}, ValueError, r"row_ptr must run from 0 to nnz = 3 .*, got 0 to 4"),
    ("spmv_f32", lambda: _csr(row_ptr=(0, 3, 2, 3)), {}, ValueError, "row_ptr must not decrease"),
    # column 3 of a 3-column matrix: the kernel would read past x
    ("spmv_f32", lambda: _csr(col=(0, 3, 1)), {}, ValueError, r"between 0 and cols - 1 = 2"),
    ("spmv_f32", lambda: _csr(col=(0, -1, 1)), {}, ValueError, r"between 0 and cols - 1 = 2"),
    ("spmv_f32", lambda: _csr(), {"grid_limit": 4}, ValueError, "grid_limit is not supported"),
    ("spmv_f32", lambda: _csr(), {"block": 0}, ValueError, "block"),
    ("spmv_f32", lambda: _csr(), {"out": [0.0] * 3}, TypeError, "out must be a torch.Tensor"),
])
def test_presets_reject_the_wrong_inputs_before_allocating(entry, preset, args, options, error, expected,
                                                           monkeypatch, tmp_path):
    kernel = HIPKernel("partial_sum", REDUCE_SOURCE, object(), "test", tmp_path, 0.0, False, {"preset": preset})
    operation = kernel if entry == "call" else kernel.prepare
    def must_not_allocate(*args, **kwargs):
        raise AssertionError("invalid inputs allocated an output")
    monkeypatch.setattr(torch, "empty_like", must_not_allocate)
    monkeypatch.setattr(torch, "zeros", must_not_allocate)
    monkeypatch.setattr(torch, "empty", must_not_allocate)
    with pytest.raises(error, match=expected):
        operation(*args(), **options)


class _RecordingModule:
    """Stands in for a compiled module: records validate/launch calls instead of running a kernel; launch returns out,
    the argument in front of block and grid_limit."""

    def __init__(self):
        self.calls = []

    def validate(self, *args):
        self.calls.append(("validate", args))

    def launch(self, *args):
        self.calls.append(("launch", args))
        return args[-3]


@pytest.mark.parametrize("entry", ["call", "prepare"])
@pytest.mark.parametrize("n,block,grid_limit,blocks", [
    (1000, 256, None, 4), (1000, 256, 2, 2),
    (1000, 256, 99, 4),  # a cap above the full grid launches the full grid, as in the C++ template
    (1, 256, None, 1), (1024, 1024, None, 1),
])
def test_reduce_preset_gives_each_block_one_zeroed_output_element(entry, n, block, grid_limit, blocks,
                                                                   monkeypatch, tmp_path):
    module = _RecordingModule()
    kernel = HIPKernel("partial_sum", REDUCE_SOURCE, module, "test", tmp_path, 0.0, False, {"preset": "reduce_f32"})
    requests, cpu_zeros = [], torch.zeros
    def zeros(*size, **options):  # the GPU-looking input asks for a GPU output: record it, allocate on the CPU
        requests.append((size, options))
        return cpu_zeros(*size, dtype=options["dtype"])
    monkeypatch.setattr(torch, "zeros", zeros)
    x = _gpu_looking(n)
    out = kernel(x, block=block, grid_limit=grid_limit) if entry == "call" else \
        kernel.prepare(x, block=block, grid_limit=grid_limit)()
    assert requests == [((blocks,), {"dtype": torch.float32, "device": torch.device("cuda")})]
    assert out.shape == (blocks,) and not out.any()
    assert module.calls[-1] == ("launch", (x, out, block, grid_limit or 0))
    assert [name for name, _ in module.calls] == (["launch"] if entry == "call" else ["validate", "launch"])


@pytest.mark.parametrize("entry", ["call", "prepare"])
@pytest.mark.parametrize("shape,grid_limit", [((5,), None), ((3, 7), None), ((2, 3, 4), 2)])
def test_rows_preset_gives_an_output_shaped_like_x(entry, shape, grid_limit, monkeypatch, tmp_path):
    module = _RecordingModule()
    kernel = HIPKernel("softmax_rows", ROWS_SOURCE, module, "test", tmp_path, 0.0, False, {"preset": "rows_f32"})
    requests = []
    def empty_like(tensor, **options):  # the GPU-looking input asks for a GPU output: record it, allocate on the CPU
        requests.append(tensor)
        return torch.ones(tensor.shape)
    monkeypatch.setattr(torch, "empty_like", empty_like)
    x = torch.Tensor._make_subclass(_GpuLooking, torch.ones(shape))
    out = kernel(x, grid_limit=grid_limit) if entry == "call" else kernel.prepare(x, grid_limit=grid_limit)()
    assert len(requests) == 1 and requests[0] is x and out.shape == x.shape  # one output element per input element
    assert module.calls[-1] == ("launch", (x, out, 256, grid_limit or 0))
    assert [name for name, _ in module.calls] == (["launch"] if entry == "call" else ["validate", "launch"])


@pytest.mark.parametrize("entry", ["call", "prepare"])
@pytest.mark.parametrize("with_b,grid_limit", [(True, None), (False, None), (True, 2)])
def test_norm_preset_passes_w_and_b_or_none_with_an_output_shaped_like_x(entry, with_b, grid_limit, monkeypatch,
                                                                         tmp_path):
    module = _RecordingModule()
    kernel = HIPKernel("layer_rows", NORM_SOURCE, module, "test", tmp_path, 0.0, False, {"preset": "norm_f32"})
    requests = []
    def empty_like(tensor, **options):  # the GPU-looking input asks for a GPU output: record it, allocate on the CPU
        requests.append(tensor)
        return torch.ones(tensor.shape)
    monkeypatch.setattr(torch, "empty_like", empty_like)
    x, w, b = _gpu_looking((3, 7)), _gpu_looking(7), _gpu_looking(7) if with_b else None
    out = kernel(x, w, b, grid_limit=grid_limit) if entry == "call" else \
        kernel.prepare(x, w, b, grid_limit=grid_limit)()
    assert len(requests) == 1 and requests[0] is x and out.shape == x.shape  # one output element per input element
    assert module.calls[-1] == ("launch", (x, w, b, out, 256, grid_limit or 0))  # no b: None, a null pointer in C++
    assert [name for name, _ in module.calls] == (["launch"] if entry == "call" else ["validate", "launch"])


@pytest.mark.parametrize("entry", ["call", "prepare"])
@pytest.mark.parametrize("preset,block,grid_limit", [("group_out_f32", 256, None), ("group_out_f32", 64, 3),
                                                     ("thread_out_f32", 128, None), ("thread_out_f32", 256, 2)])
def test_out_presets_launch_into_the_callers_out_without_allocating(entry, preset, block, grid_limit, monkeypatch,
                                                                     tmp_path):
    module = _RecordingModule()
    kernel = HIPKernel("row_sum", ROW_SUM_SOURCE, module, "test", tmp_path, 0.0, False, {"preset": preset})
    def must_not_allocate(*args, **kwargs):
        raise AssertionError("the caller's out decides the grid: nothing else may be allocated")
    for name in ("empty_like", "zeros", "empty"):
        monkeypatch.setattr(torch, name, must_not_allocate)
    x, out = _gpu_looking((3, 7)), _gpu_looking(7)
    result = kernel(x, out=out, block=block, grid_limit=grid_limit) if entry == "call" else \
        kernel.prepare(x, out=out, block=block, grid_limit=grid_limit)()
    assert result is out
    assert module.calls[-1] == ("launch", (x, out, block, grid_limit or 0))
    assert [name for name, _ in module.calls] == (["launch"] if entry == "call" else ["validate", "launch"])


@pytest.mark.parametrize("entry", ["call", "prepare"])
@pytest.mark.parametrize("preset,dtype,looking", [("matmul_f32", torch.float32, _gpu_looking),
                                                  ("matmul_f16", torch.float16, _gpu_looking_half)])
def test_matmul_preset_gives_an_m_by_n_output(entry, preset, dtype, looking, monkeypatch, tmp_path):
    module = _RecordingModule()
    kernel = HIPKernel("matmul", MATMUL_SOURCE, module, "test", tmp_path, 0.0, False, {"preset": preset})
    requests, cpu_empty = [], torch.empty
    def empty(*size, **options):  # the GPU-looking inputs ask for a GPU output: record it, allocate on the CPU
        requests.append((size, options))
        return cpu_empty(*size, dtype=options["dtype"])
    monkeypatch.setattr(torch, "empty", empty)
    a, b = looking((3, 5)), looking((5, 7))
    out = kernel(a, b, block=64) if entry == "call" else kernel.prepare(a, b, block=64)()
    assert requests == [(((3, 7),), {"dtype": dtype, "device": torch.device("cuda")})]  # M x N, the preset's dtype
    assert out.shape == (3, 7)
    assert module.calls[-1] == ("launch", (a, b, out, 64, 0))  # no grid cap: the tiles decide the grid
    assert [name for name, _ in module.calls] == (["launch"] if entry == "call" else ["validate", "launch"])


@pytest.mark.parametrize("entry", ["call", "prepare"])
def test_attention_preset_gives_an_output_shaped_like_q(entry, monkeypatch, tmp_path):
    module = _RecordingModule()
    kernel = HIPKernel("attn", MATMUL_SOURCE, module, "test", tmp_path, 0.0, False, {"preset": "attention_f16"})
    requests = []
    def empty_like(tensor, **options):  # the GPU-looking q asks for a GPU output: record it, allocate on the CPU
        requests.append(tensor)
        return torch.ones(tensor.shape, dtype=tensor.dtype)
    monkeypatch.setattr(torch, "empty_like", empty_like)
    q, k, v = _gpu_looking_half((2, 3, 8)), _gpu_looking_half((2, 5, 8)), _gpu_looking_half((2, 5, 8))
    out = kernel(q, k, v, block=64) if entry == "call" else kernel.prepare(q, k, v, block=64)()
    assert len(requests) == 1 and requests[0] is q and out.shape == q.shape  # N queries of each head, D values each
    assert module.calls[-1] == ("launch", (q, k, v, out, 64, 0))  # no grid cap: the queries decide the grid
    assert [name for name, _ in module.calls] == (["launch"] if entry == "call" else ["validate", "launch"])


@pytest.mark.parametrize("preset", ["attention_f16", "conv3x3_f16", "qmatmul_i8", "spmv_f32"])
def test_tiled_presets_take_no_grid_limit_at_compile_time(preset):
    with pytest.raises(ValueError, match="--grid-limit is not supported"):
        compile_kernel("tiled", MATMUL_SOURCE, preset=preset, entry="tiled", grid_limit=4)


@pytest.mark.parametrize("entry", ["call", "prepare"])
def test_conv_preset_gives_an_output_with_one_channel_per_filter(entry, monkeypatch, tmp_path):
    module = _RecordingModule()
    kernel = HIPKernel("conv", MATMUL_SOURCE, module, "test", tmp_path, 0.0, False, {"preset": "conv3x3_f16"})
    requests, cpu_empty = [], torch.empty
    def empty(*size, **options):  # the GPU-looking inputs ask for a GPU output: record it, allocate on the CPU
        requests.append((size, options))
        return cpu_empty(*size, dtype=options["dtype"])
    monkeypatch.setattr(torch, "empty", empty)
    x, w = _gpu_looking_half((2, 5, 7, 8)), _gpu_looking_half((3, 3, 3, 8))
    out = kernel(x, w, block=128) if entry == "call" else kernel.prepare(x, w, block=128)()
    # stride 1 and one ring of zero padding: the image keeps its size, each of the K = 3 filters gives one channel
    assert requests == [(((2, 5, 7, 3),), {"dtype": torch.float16, "device": torch.device("cuda")})]
    assert module.calls[-1] == ("launch", (x, w, out, 128, 0))  # no grid cap: the tiles decide the grid
    assert [name for name, _ in module.calls] == (["launch"] if entry == "call" else ["validate", "launch"])


@pytest.mark.parametrize("entry", ["call", "prepare"])
def test_qmatmul_preset_passes_both_scales_and_gives_an_m_by_n_fp16_output(entry, monkeypatch, tmp_path):
    module = _RecordingModule()
    kernel = HIPKernel("qmm", MATMUL_SOURCE, module, "test", tmp_path, 0.0, False, {"preset": "qmatmul_i8"})
    requests, cpu_empty = [], torch.empty
    def empty(*size, **options):  # the GPU-looking inputs ask for a GPU output: record it, allocate on the CPU
        requests.append((size, options))
        return cpu_empty(*size, dtype=options["dtype"])
    monkeypatch.setattr(torch, "empty", empty)
    a, b, sa, sb = _gpu_looking_int8((3, 32)), _gpu_looking_int8((5, 32)), _gpu_looking(3), _gpu_looking(5)
    out = kernel(a, b, sa, sb, block=64) if entry == "call" else kernel.prepare(a, b, sa, sb, block=64)()
    assert requests == [(((3, 5),), {"dtype": torch.float16, "device": torch.device("cuda")})]  # M x N, FP16
    assert module.calls[-1] == ("launch", (a, b, sa, sb, out, 64, 0))
    assert [name for name, _ in module.calls] == (["launch"] if entry == "call" else ["validate", "launch"])


@pytest.mark.parametrize("entry", ["call", "prepare"])
@pytest.mark.parametrize("row_ptr,col", [((0, 2, 2, 3), (0, 2, 1)), ((0, 0, 0, 0), ())])  # the second one has no entries
def test_spmv_preset_passes_the_csr_and_gives_one_fp32_value_per_row(entry, row_ptr, col, monkeypatch, tmp_path):
    module = _RecordingModule()
    kernel = HIPKernel("spmv", SPMV_SOURCE, module, "test", tmp_path, 0.0, False, {"preset": "spmv_f32"})
    requests, cpu_empty = [], torch.empty
    def empty(*size, **options):  # the GPU-looking inputs ask for a GPU output: record it, allocate on the CPU
        requests.append((size, options))
        return cpu_empty(*size, dtype=options["dtype"])
    monkeypatch.setattr(torch, "empty", empty)
    csr = _csr(row_ptr, col)
    out = kernel(*csr, block=64) if entry == "call" else kernel.prepare(*csr, block=64)()
    assert requests == [((3,), {"dtype": torch.float32, "device": torch.device("cuda")})]  # rows = len(row_ptr) - 1
    assert module.calls[-1] == ("launch", (*csr, out, 64, 0))  # no grid cap: BM rows per block decide the grid
    assert [name for name, _ in module.calls] == (["launch"] if entry == "call" else ["validate", "launch"])


def test_out_presets_have_no_torch_op(tmp_path):
    # A functional op would have to allocate an out, and out is what decides the grid of these presets.
    for preset in ("group_out_f32", "thread_out_f32"):
        kernel = HIPKernel("row_sum", ROW_SUM_SOURCE, object(), f"test-{preset}", tmp_path, 0.0, False,
                           {"preset": preset})
        with pytest.raises(TypeError, match=r"call row_sum\(x, out=\.\.\.\) directly"):
            kernel.op


@pytest.mark.parametrize("entry", ["call", "prepare"])
@pytest.mark.parametrize("shape,k,grid_limit", [((7,), 3, None), ((3, 7), 7, None), ((2, 3, 4), 1, 2)])
def test_topk_preset_gives_values_and_int64_indices_with_k_in_the_last_dimension(entry, shape, k, grid_limit,
                                                                                  monkeypatch, tmp_path):
    module = _RecordingModule()
    kernel = HIPKernel("topk", TOPK_SOURCE, module, "test", tmp_path, 0.0, False, {"preset": "topk_f32"})
    requests, cpu_empty = [], torch.empty
    def empty(*size, **options):  # the GPU-looking input asks for GPU outputs: record them, allocate on the CPU
        requests.append((size, options))
        return cpu_empty(*size, dtype=options["dtype"])
    monkeypatch.setattr(torch, "empty", empty)
    x = _gpu_looking(shape)
    if entry == "call":
        kernel(x, k, grid_limit=grid_limit)
    else:
        kernel.prepare(x, k, grid_limit=grid_limit)()
    want, cuda = (*shape[:-1], k), torch.device("cuda")
    assert requests == [((want,), {"dtype": torch.float32, "device": cuda}),
                        ((want,), {"dtype": torch.int64, "device": cuda})]
    name, (got_x, values, indices, got_k, block, grid) = module.calls[-1]
    assert name == "launch" and got_x is x and (got_k, block, grid) == (k, 256, grid_limit or 0)
    assert (values.dtype, indices.dtype, values.shape, indices.shape) == (torch.float32, torch.int64, want, want)
    assert [name for name, _ in module.calls] == (["launch"] if entry == "call" else ["validate", "launch"])


def test_topk_preset_launches_into_the_callers_values_and_indices(monkeypatch, tmp_path):
    module = _RecordingModule()
    kernel = HIPKernel("topk", TOPK_SOURCE, module, "test", tmp_path, 0.0, False, {"preset": "topk_f32"})
    def must_not_allocate(*args, **kwargs):
        raise AssertionError("the caller passed both outputs")
    monkeypatch.setattr(torch, "empty", must_not_allocate)
    x, values, indices = _gpu_looking((3, 7)), _gpu_looking((3, 2)), _gpu_looking((3, 2))
    kernel(x, 2, out=(values, indices), block=64)
    assert module.calls[-1] == ("launch", (x, values, indices, 2, 64, 0))  # dtypes and shapes: C++ checks them


def test_artifacts_are_independent_of_working_directory(monkeypatch, tmp_path):
    before = artifact_root()
    monkeypatch.chdir(tmp_path)
    assert artifact_root() == before
    override = tmp_path / "generated"
    monkeypatch.setenv("HELLO_GPU_ARTIFACTS", str(override))
    assert artifact_root() == override
    monkeypatch.setenv("HELLO_GPU_ARTIFACTS", "relative")
    with pytest.raises(ValueError, match="absolute"):
        artifact_root()


def test_architecture_defaults_to_visible_gpu_and_override_is_explicit(monkeypatch):
    monkeypatch.delenv("PYTORCH_ROCM_ARCH", raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(gcnArchName="gfx9999:sramecc-"))
    assert hip._target_architecture() == "gfx9999"
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx1100;gfx1201")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: pytest.fail("override need not query GPU"))
    assert hip._target_architecture() == "gfx1100;gfx1201"


@pytest.mark.parametrize("cap", [0, -1, 1.5, True, 2**31])
def test_invalid_grid_cap_rejected_before_compilation(cap):
    with pytest.raises((TypeError, ValueError), match="grid_limit"):
        compile_kernel("invalid_cap", SOURCE, grid_limit=cap)


def test_grid_cap_controls_launch_and_prepared_calls(kernels):
    source = r"""
__global__ void kernel(const float* a, const float* b, float* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += blockDim.x * gridDim.x) {
        out[i] = a[i] + b[i] + gridDim.x;
    }
}
"""
    limited = compile_kernel("grid_probe", source, grid_limit=2)
    full = compile_kernel("grid_probe", source)
    assert limited.build_id != full.build_id
    a = torch.arange(1025, dtype=torch.float32, device="cuda")
    b, out = torch.ones_like(a), torch.empty_like(a)
    for fn, blocks in ((lambda: limited(a, b), 2),
                       (limited.prepare(a, b, grid_limit=1, out=out), 1),
                       (lambda: limited.op(a, b, grid_limit=3), 3),
                       (lambda: full(a, b), 5)):
        torch.testing.assert_close(fn(), a + b + blocks, rtol=0, atol=0)
