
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
int64_t blocks_for(int64_t n, int64_t block, int64_t grid_limit) {
    const int64_t full_grid = (n + block - 1) / block;
    return grid_limit > 0 && grid_limit < full_grid ? grid_limit : full_grid;
}
}

// thread_out_f32: x is read as rows x cols with cols = x.size(-1); out is the caller's FP32 tensor of any shape, one
// element per thread: thread i = blockIdx.x * blockDim.x + threadIdx.x writes out[i], so the grid has
// ceil(out.numel() / block) blocks (a positive grid_limit caps it, for kernels that loop over outputs). Threads past the
// last element of out get no output; the kernel must check i against the number of outputs (rows or cols) itself.
void validate(torch::Tensor x, torch::Tensor out, int64_t block, int64_t grid_limit) {
    check_tensor(x, "x");
    check_tensor(out, "out");
    TORCH_CHECK(x.device() == out.device(), "x and out must be on the same GPU");
    TORCH_CHECK(x.dim() >= 1 && x.numel() > 0,
                "x must have at least one dimension and one element: it is read as rows x cols with cols = x.size(-1)");
    TORCH_CHECK(out.numel() > 0, "out must have at least one element: the grid has one thread per element of out");
    TORCH_CHECK(x.numel() <= std::numeric_limits<int>::max(), "n exceeds the int32 kernel ABI");
    TORCH_CHECK(out.numel() <= std::numeric_limits<int>::max(), "out exceeds the int32 kernel ABI");
    TORCH_CHECK(!overlaps(out, x), "out must not overlap x");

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

torch::Tensor launch(torch::Tensor x, torch::Tensor out, int64_t block, int64_t grid_limit) {
    // Recheck tensor metadata because callers may resize/rebind tensors after prepare().
    validate(x, out, block, grid_limit);
    const c10::cuda::CUDAGuard guard(x.device());
    const int cols = static_cast<int>(x.size(-1));
    const int rows = static_cast<int>(x.numel() / cols);
    const auto stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    const unsigned int grid = static_cast<unsigned int>(blocks_for(out.numel(), block, grid_limit));
    hipLaunchKernelGGL(__HELLO_GPU_KERNEL_ENTRY__, dim3(grid), dim3(static_cast<unsigned int>(block)), 0, stream,
                       x.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "HIP kernel launch failed: ", hipGetErrorString(status));
    return out;
}
