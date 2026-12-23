

#line 1 "hello_gpu_generated_wrapper"
namespace {
void check_tensor(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a ROCm GPU Tensor");
    TORCH_CHECK(t.scalar_type() == torch::kFloat16, name, " must have dtype torch.float16");
    TORCH_CHECK(t.layout() == torch::kStrided && t.is_contiguous(),
                name, " must be a contiguous strided Tensor");
    TORCH_CHECK(!t.requires_grad(), name, " must not require gradients: this adapter is forward-only");
    TORCH_CHECK(!t.is_neg() && !t.is_conj(), name, " must not have unresolved view bits");
}
bool overlaps(const torch::Tensor& a, const torch::Tensor& b) {
    if (a.numel() == 0 || b.numel() == 0) return false;
    const auto x = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto y = reinterpret_cast<uintptr_t>(b.data_ptr());
    const auto nx = static_cast<uintptr_t>(a.numel()) * sizeof(_Float16);
    const auto ny = static_cast<uintptr_t>(b.numel()) * sizeof(_Float16);
    return x < y + ny && y < x + nx;
}
}

// matmul_f16: out = a @ b with a (M x K), b (K x N) and out (M x N), all row-major FP16. Block (x, y) writes the BM x BN tile
// of out that starts at row y * BM and column x * BN, so the grid is ceil(N / BN) x ceil(M / BM); BM and BN are the
// constexpr ints of the kernel source. Each block has `block` threads in one dimension; the tiles decide the grid, so a
// positive grid_limit is rejected.
static_assert(BM > 0 && BN > 0, "matmul_f16: the kernel source must define constexpr int BM and BN, the rows and columns of out one block writes");

void validate(torch::Tensor a, torch::Tensor b, torch::Tensor out, int64_t block, int64_t grid_limit) {
    check_tensor(a, "a");
    check_tensor(b, "b");
    check_tensor(out, "out");
    TORCH_CHECK(a.device() == b.device() && a.device() == out.device(), "a, b and out must be on the same GPU");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be matrices: a is M x K and b is K x N");
    TORCH_CHECK(a.size(1) == b.size(0), "a is M x K and b must be K x N: a has ", a.size(1), " columns, b has ",
                b.size(0), " rows");
    TORCH_CHECK(a.numel() > 0 && b.numel() > 0, "M, N and K must all be at least 1");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == a.size(0) && out.size(1) == b.size(1),
                "out must be M x N = ", a.size(0), " x ", b.size(1));
    TORCH_CHECK(a.numel() <= std::numeric_limits<int>::max() && b.numel() <= std::numeric_limits<int>::max() &&
                out.numel() <= std::numeric_limits<int>::max(),
                "a, b and out must each have at most 2^31 - 1 elements: the int32 kernel ABI");
    TORCH_CHECK(!overlaps(out, a) && !overlaps(out, b), "out must not overlap either input");
    TORCH_CHECK(grid_limit == 0, "matmul_f16 launches one block per BM x BN tile of out: grid_limit is not supported");

    // ROCm PyTorch keeps the public CUDA namespace in HIPGuard.h.
    const c10::cuda::CUDAGuard guard(a.device());
    int max_threads = 0;
    auto status = hipDeviceGetAttribute(&max_threads, hipDeviceAttributeMaxThreadsPerBlock, a.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    TORCH_CHECK(block > 0 && block <= max_threads,
                "block must be between 1 and ", max_threads, " on this GPU");
    int max_x = 0, max_y = 0;
    status = hipDeviceGetAttribute(&max_x, hipDeviceAttributeMaxGridDimX, a.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    status = hipDeviceGetAttribute(&max_y, hipDeviceAttributeMaxGridDimY, a.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    const int64_t tiles_n = (b.size(1) + BN - 1) / BN, tiles_m = (a.size(0) + BM - 1) / BM;
    TORCH_CHECK(tiles_n <= max_x && tiles_m <= max_y, "the grid would be ", tiles_n, " x ", tiles_m,
                " blocks (BN = ", BN, ", BM = ", BM, "), more than this GPU's ", max_x, " x ", max_y,
                ": use a larger tile");
}

torch::Tensor launch(torch::Tensor a, torch::Tensor b, torch::Tensor out, int64_t block, int64_t grid_limit) {
    // Recheck tensor metadata because callers may resize/rebind tensors after prepare().
    validate(a, b, out, block, grid_limit);
    const c10::cuda::CUDAGuard guard(a.device());
    const int M = static_cast<int>(a.size(0)), K = static_cast<int>(a.size(1)), N = static_cast<int>(b.size(1));
    const auto stream = c10::hip::getCurrentHIPStream(a.get_device()).stream();
    const dim3 grid(static_cast<unsigned int>((int64_t{N} + BN - 1) / BN),
                    static_cast<unsigned int>((int64_t{M} + BM - 1) / BM));
    hipLaunchKernelGGL(__HELLO_GPU_KERNEL_ENTRY__, grid, dim3(static_cast<unsigned int>(block)), 0, stream,
                       reinterpret_cast<const _Float16*>(a.data_ptr<at::Half>()),
                       reinterpret_cast<const _Float16*>(b.data_ptr<at::Half>()),
                       reinterpret_cast<_Float16*>(out.data_ptr<at::Half>()), M, N, K);
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "HIP kernel launch failed: ", hipGetErrorString(status));
    return out;
}
