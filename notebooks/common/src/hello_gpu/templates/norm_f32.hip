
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
bool overlaps(const torch::Tensor& a, const torch::Tensor& b) {
    if (a.numel() == 0 || b.numel() == 0) return false;
    const auto x = reinterpret_cast<uintptr_t>(a.data_ptr<float>());
    const auto y = reinterpret_cast<uintptr_t>(b.data_ptr<float>());
    const auto nx = static_cast<uintptr_t>(a.numel()) * sizeof(float);
    const auto ny = static_cast<uintptr_t>(b.numel()) * sizeof(float);
    return x < y + ny && y < x + nx;
}
void check_column(const torch::Tensor& x, const torch::Tensor& t, const char* name) {
    check_tensor(t, name);
    TORCH_CHECK(t.device() == x.device(), "x and ", name, " must be on the same GPU");
    TORCH_CHECK(t.dim() == 1 && t.size(0) == x.size(-1),
                name, " must be one-dimensional with x.size(-1) elements: one value per column");
}
}

// norm_f32: x is read as rows × cols with cols = x.size(-1); w, and b when given, hold one value per column.
// Block g handles row g, so the grid has rows blocks (a positive grid_limit caps it, for kernels that loop over
// rows); out has the shape of x. Without b (RMSNorm) the kernel gets a null pointer for it. block must be a
// multiple of the wave size, because block_max and block_sum (rows_f32_helpers.hip) combine whole waves.
void validate(torch::Tensor x, torch::Tensor w, std::optional<torch::Tensor> b, torch::Tensor out, int64_t block,
              int64_t grid_limit) {
    check_tensor(x, "x");
    check_tensor(out, "out");
    TORCH_CHECK(x.device() == out.device(), "x and out must be on the same GPU");
    TORCH_CHECK(x.dim() >= 1 && x.numel() > 0,
                "x must have at least one dimension and one element: rows run along its last dimension");
    check_column(x, w, "w");
    if (b.has_value()) check_column(x, *b, "b");
    TORCH_CHECK(out.sizes() == x.sizes(), "out must have the same shape as x");
    TORCH_CHECK(x.numel() <= std::numeric_limits<int>::max(), "n exceeds the int32 kernel ABI");
    TORCH_CHECK(!overlaps(out, x) && !overlaps(out, w) && !(b.has_value() && overlaps(out, *b)),
                "out must not overlap any input");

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
                " on this GPU): block_max and block_sum combine whole waves");
}

torch::Tensor launch(torch::Tensor x, torch::Tensor w, std::optional<torch::Tensor> b, torch::Tensor out,
                     int64_t block, int64_t grid_limit) {
    // Recheck tensor metadata because callers may resize/rebind tensors after prepare().
    validate(x, w, b, out, block, grid_limit);
    const c10::cuda::CUDAGuard guard(x.device());
    const int cols = static_cast<int>(x.size(-1));
    const int rows = static_cast<int>(x.numel() / cols);
    const auto stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    const unsigned int grid = static_cast<unsigned int>(grid_limit > 0 && grid_limit < rows ? grid_limit : rows);
    const float* bias = b.has_value() ? b->data_ptr<float>() : nullptr;
    hipLaunchKernelGGL(__HELLO_GPU_KERNEL_ENTRY__, dim3(grid), dim3(static_cast<unsigned int>(block)), 0, stream,
                       x.data_ptr<float>(), w.data_ptr<float>(), bias, out.data_ptr<float>(), rows, cols);
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "HIP kernel launch failed: ", hipGetErrorString(status));
    return out;
}
