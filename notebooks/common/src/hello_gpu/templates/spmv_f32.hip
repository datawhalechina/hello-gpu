

#line 1 "hello_gpu_generated_wrapper"
namespace {
void check_tensor(const torch::Tensor& t, const char* name, torch::ScalarType dtype, const char* dtype_name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a ROCm GPU Tensor");
    TORCH_CHECK(t.scalar_type() == dtype, name, " must have dtype ", dtype_name);
    TORCH_CHECK(t.layout() == torch::kStrided && t.is_contiguous(),
                name, " must be a contiguous strided Tensor");
    TORCH_CHECK(!t.requires_grad(), name, " must not require gradients: this adapter is forward-only");
    TORCH_CHECK(!t.is_neg() && !t.is_conj(), name, " must not have unresolved view bits");
}
bool overlaps(const torch::Tensor& a, const torch::Tensor& b) {
    if (a.numel() == 0 || b.numel() == 0) return false;
    const auto x = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto y = reinterpret_cast<uintptr_t>(b.data_ptr());
    const auto nx = static_cast<uintptr_t>(a.numel()) * a.element_size();
    const auto ny = static_cast<uintptr_t>(b.numel()) * b.element_size();
    return x < y + ny && y < x + nx;
}
}

// spmv_f32: out = A x with A stored in CSR: row_ptr has rows + 1 int32 values and row i owns positions row_ptr[i] to
// row_ptr[i + 1] - 1 of col (int32 column indices) and val (FP32 values); x has cols FP32 values and out has rows.
// Block g writes rows g * BM to g * BM + BM - 1 of out, so the grid is ceil(rows / BM); BM is a constexpr int of the
// kernel source. The kernel gets (row_ptr, col, val, x, out, rows, cols). Each block has `block` threads in one
// dimension, a multiple of the wave size (block_sum from rows_f32_helpers.hip combines whole waves); the rows decide
// the grid, so a positive grid_limit is rejected. hello_gpu checks the contents of row_ptr and col once in Python
// (row_ptr runs from 0 to nnz, every column index is inside x); here only the metadata, before every launch.
static_assert(BM > 0, "spmv_f32: the kernel source must define constexpr int BM, the rows of out one block writes");

void validate(torch::Tensor row_ptr, torch::Tensor col, torch::Tensor val, torch::Tensor x, torch::Tensor out,
              int64_t block, int64_t grid_limit) {
    check_tensor(row_ptr, "row_ptr", torch::kInt32, "torch.int32");
    check_tensor(col, "col", torch::kInt32, "torch.int32");
    check_tensor(val, "val", torch::kFloat32, "torch.float32");
    check_tensor(x, "x", torch::kFloat32, "torch.float32");
    check_tensor(out, "out", torch::kFloat32, "torch.float32");
    TORCH_CHECK(row_ptr.device() == col.device() && row_ptr.device() == val.device() && row_ptr.device() == x.device() &&
                row_ptr.device() == out.device(), "row_ptr, col, val, x and out must be on the same GPU");
    TORCH_CHECK(row_ptr.dim() == 1 && row_ptr.numel() >= 2,
                "row_ptr must be one-dimensional with rows + 1 values, at least 2 (one row)");
    TORCH_CHECK(col.dim() == 1 && val.dim() == 1 && col.numel() == val.numel(),
                "col and val must be one-dimensional with one value per stored entry (nnz each)");
    TORCH_CHECK(x.dim() == 1 && x.numel() > 0, "x must be one-dimensional with cols >= 1 values");
    TORCH_CHECK(out.dim() == 1 && out.numel() == row_ptr.numel() - 1,
                "out must be one-dimensional with rows = ", row_ptr.numel() - 1, " values");
    TORCH_CHECK(row_ptr.numel() <= std::numeric_limits<int>::max() && col.numel() <= std::numeric_limits<int>::max() &&
                x.numel() <= std::numeric_limits<int>::max(),
                "row_ptr, col, val and x must each have at most 2^31 - 1 elements: the int32 kernel ABI");
    TORCH_CHECK(!overlaps(out, row_ptr) && !overlaps(out, col) && !overlaps(out, val) && !overlaps(out, x),
                "out must not overlap any input");
    TORCH_CHECK(grid_limit == 0, "spmv_f32 launches one block per BM rows of out: grid_limit is not supported");

    // ROCm PyTorch keeps the public CUDA namespace in HIPGuard.h.
    const c10::cuda::CUDAGuard guard(x.device());
    int max_threads = 0;
    auto status = hipDeviceGetAttribute(&max_threads, hipDeviceAttributeMaxThreadsPerBlock, x.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    TORCH_CHECK(block > 0 && block <= max_threads,
                "block must be between 1 and ", max_threads, " on this GPU");
    int wave = 0;
    status = hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, x.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    TORCH_CHECK(wave > 0 && block % wave == 0, "block must be a multiple of the wave size (", wave,
                " on this GPU): block_sum combines whole waves");
    int max_x = 0;
    status = hipDeviceGetAttribute(&max_x, hipDeviceAttributeMaxGridDimX, x.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    const int64_t blocks = (row_ptr.numel() - 1 + BM - 1) / BM;
    TORCH_CHECK(blocks <= max_x, "the grid would be ", blocks, " blocks (BM = ", BM, "), more than this GPU's ", max_x,
                ": use a larger BM");
}

torch::Tensor launch(torch::Tensor row_ptr, torch::Tensor col, torch::Tensor val, torch::Tensor x, torch::Tensor out,
                     int64_t block, int64_t grid_limit) {
    // Recheck tensor metadata because callers may resize/rebind tensors after prepare().
    validate(row_ptr, col, val, x, out, block, grid_limit);
    const c10::cuda::CUDAGuard guard(x.device());
    const int rows = static_cast<int>(row_ptr.numel() - 1), cols = static_cast<int>(x.numel());
    const auto stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    const dim3 grid(static_cast<unsigned int>((int64_t{rows} + BM - 1) / BM));
    hipLaunchKernelGGL(__HELLO_GPU_KERNEL_ENTRY__, grid, dim3(static_cast<unsigned int>(block)), 0, stream,
                       row_ptr.data_ptr<int>(), col.data_ptr<int>(), val.data_ptr<float>(), x.data_ptr<float>(),
                       out.data_ptr<float>(), rows, cols);
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "HIP kernel launch failed: ", hipGetErrorString(status));
    return out;
}
