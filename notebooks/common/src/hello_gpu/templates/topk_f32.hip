
#line 1 "hello_gpu_generated_wrapper"
namespace {
void check_tensor(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a ROCm GPU Tensor");
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must have dtype torch.float32");
    TORCH_CHECK(t.layout() == torch::kStrided && t.is_contiguous(),
                name, " must be a contiguous strided Tensor");
    TORCH_CHECK(!t.requires_grad(), name, " must not require gradients: this adapter is forward-only");
    TORCH_CHECK(!t.is_neg() && !t.is_conj(), name, " must not have unresolved view bits");
}
void check_indices(const torch::Tensor& t) {
    TORCH_CHECK(t.is_cuda(), "indices must be a ROCm GPU Tensor");
    TORCH_CHECK(t.scalar_type() == torch::kInt64, "indices must have dtype torch.int64");
    TORCH_CHECK(t.layout() == torch::kStrided && t.is_contiguous(), "indices must be a contiguous strided Tensor");
}
// Byte ranges, because indices holds int64 and the others float.
bool overlaps(const torch::Tensor& a, const torch::Tensor& b) {
    if (a.numel() == 0 || b.numel() == 0) return false;
    const auto x = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto y = reinterpret_cast<uintptr_t>(b.data_ptr());
    const auto nx = static_cast<uintptr_t>(a.numel()) * a.element_size();
    const auto ny = static_cast<uintptr_t>(b.numel()) * b.element_size();
    return x < y + ny && y < x + nx;
}
}

// topk_f32: x is read as rows x cols with cols = x.size(-1). Block g handles row g, so the grid has rows blocks
// (a positive grid_limit caps it, for kernels that loop over rows). values (FP32) and indices (int64) have the shape of
// x with the last dimension replaced by k: row g's t-th result goes to values[g * k + t] and indices[g * k + t].
// block must be a multiple of the wave size, because block_max, block_sum (rows_f32_helpers.hip) and block_argmax
// (topk_f32_helpers.hip) combine whole waves.
void validate(torch::Tensor x, torch::Tensor values, torch::Tensor indices, int64_t k, int64_t block,
              int64_t grid_limit) {
    check_tensor(x, "x");
    check_tensor(values, "values");
    check_indices(indices);
    TORCH_CHECK(x.device() == values.device() && x.device() == indices.device(),
                "x, values and indices must be on the same GPU");
    TORCH_CHECK(x.dim() >= 1 && x.numel() > 0,
                "x must have at least one dimension and one element: rows run along its last dimension");
    TORCH_CHECK(k >= 1 && k <= x.size(-1), "k must be between 1 and x.size(-1) = ", x.size(-1), ", got ", k);
    auto shape = x.sizes().vec();
    shape.back() = k;
    TORCH_CHECK(values.sizes() == shape && indices.sizes() == shape,
                "values and indices must have the shape of x with the last dimension k = ", k);
    TORCH_CHECK(x.numel() <= std::numeric_limits<int>::max(), "n exceeds the int32 kernel ABI");
    TORCH_CHECK(!overlaps(values, x) && !overlaps(indices, x) && !overlaps(values, indices),
                "values, indices and x must not overlap");

    TORCH_CHECK(grid_limit >= 0 && grid_limit <= std::numeric_limits<int>::max(),
                "grid_limit must be zero (full grid) or a positive int32");
    // ROCm PyTorch keeps the public CUDA namespace in HIPGuard.h.
    const c10::cuda::CUDAGuard guard(x.device());
    int max_threads = 0;
    auto status = hipDeviceGetAttribute(&max_threads, hipDeviceAttributeMaxThreadsPerBlock,
                                        x.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    TORCH_CHECK(block > 0 && block <= max_threads,
                "block must be between 1 and ", max_threads, " on this GPU");
    int wave = 0;
    status = hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, x.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    TORCH_CHECK(wave > 0 && block % wave == 0, "block must be a multiple of the wave size (", wave,
                " on this GPU): block_max, block_sum and block_argmax combine whole waves");
}

std::tuple<torch::Tensor, torch::Tensor> launch(torch::Tensor x, torch::Tensor values, torch::Tensor indices,
                                                int64_t k, int64_t block, int64_t grid_limit) {
    // Recheck tensor metadata because callers may resize/rebind tensors after prepare().
    validate(x, values, indices, k, block, grid_limit);
    const c10::cuda::CUDAGuard guard(x.device());
    const int cols = static_cast<int>(x.size(-1));
    const int rows = static_cast<int>(x.numel() / cols);
    const auto stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    const unsigned int grid = static_cast<unsigned int>(grid_limit > 0 && grid_limit < rows ? grid_limit : rows);
    hipLaunchKernelGGL(__HELLO_GPU_KERNEL_ENTRY__, dim3(grid), dim3(static_cast<unsigned int>(block)), 0, stream,
                       x.data_ptr<float>(), values.data_ptr<float>(), indices.data_ptr<int64_t>(), rows, cols,
                       static_cast<int>(k));
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "HIP kernel launch failed: ", hipGetErrorString(status));
    return {values, indices};
}
