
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
}

// bias_f32: out = f(x, bias), where element i of x sits in column i % cols and cols = x.size(-1) = bias.numel().
void validate(torch::Tensor x, torch::Tensor bias, torch::Tensor out, int64_t block, int64_t grid_limit) {
    check_tensor(x, "x");
    check_tensor(bias, "bias");
    check_tensor(out, "out");
    TORCH_CHECK(x.device() == bias.device() && x.device() == out.device(),
                "x, bias and out must be on the same GPU");
    TORCH_CHECK(x.dim() >= 1, "x must have at least one dimension: bias is added along its last dimension");
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == x.size(-1),
                "bias must be one-dimensional with x.size(-1) elements");
    TORCH_CHECK(out.sizes() == x.sizes(), "out must have the same shape as x");
    TORCH_CHECK(x.numel() <= std::numeric_limits<int>::max(), "n exceeds the int32 kernel ABI");
    TORCH_CHECK(!overlaps(out, x) && !overlaps(out, bias), "out must not overlap either input");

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
}

torch::Tensor launch(torch::Tensor x, torch::Tensor bias, torch::Tensor out, int64_t block, int64_t grid_limit) {
    // Recheck tensor metadata because callers may resize/rebind tensors after prepare().
    validate(x, bias, out, block, grid_limit);
    const c10::cuda::CUDAGuard guard(x.device());
    const int n = static_cast<int>(x.numel());
    if (n == 0) return out;
    const int cols = static_cast<int>(x.size(-1));
    const auto stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    const auto full_grid = (x.numel() + block - 1) / block;
    const unsigned int grid = static_cast<unsigned int>(
        grid_limit > 0 && grid_limit < full_grid ? grid_limit : full_grid);
    hipLaunchKernelGGL(__HELLO_GPU_KERNEL_ENTRY__, dim3(grid), dim3(static_cast<unsigned int>(block)), 0, stream,
                       x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), n, cols);
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "HIP kernel launch failed: ", hipGetErrorString(status));
    return out;
}
