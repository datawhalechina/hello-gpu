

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

// qmatmul_i8: out = (a @ b^T) * sa[:, None] * sb[None, :], an INT8 matrix product with one FP32 scale per row of a and
// one per row of b. a is M x K and b is N x K, both int8 and row-major (b is laid out like the weight of nn.Linear: row j
// holds the K weights of output j, so it is the j-th column of the B matrix); sa has M and sb has N FP32 values; out is
// M x N FP16. K must be a multiple of 16, so the 8 INT8 values one lane holds for a 16 x 16 x 16 WMMA are always 8
// adjacent, 8-byte-aligned bytes of one row. Block (x, y) writes the BM x BN tile of out that starts at row y * BM and
// column x * BN, so the grid is ceil(N / BN) x ceil(M / BM); BM and BN are the constexpr ints of the kernel source. The
// kernel gets (a, b, sa, sb, out, M, N, K). Each block has `block` threads in one dimension; the tiles decide the grid,
// so a positive grid_limit is rejected.
static_assert(BM > 0 && BN > 0, "qmatmul_i8: the kernel source must define constexpr int BM and BN, the rows and columns of out one block writes");

void validate(torch::Tensor a, torch::Tensor b, torch::Tensor sa, torch::Tensor sb, torch::Tensor out, int64_t block,
              int64_t grid_limit) {
    check_tensor(a, "a", torch::kInt8, "torch.int8");
    check_tensor(b, "b", torch::kInt8, "torch.int8");
    check_tensor(sa, "sa", torch::kFloat32, "torch.float32");
    check_tensor(sb, "sb", torch::kFloat32, "torch.float32");
    check_tensor(out, "out", torch::kFloat16, "torch.float16");
    TORCH_CHECK(a.device() == b.device() && a.device() == sa.device() && a.device() == sb.device() &&
                a.device() == out.device(), "a, b, sa, sb and out must be on the same GPU");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be matrices: a is M x K and b is N x K");
    TORCH_CHECK(a.size(1) == b.size(1), "a is M x K and b must be N x K: a has ", a.size(1), " columns, b has ",
                b.size(1));
    TORCH_CHECK(a.numel() > 0 && b.numel() > 0, "M, N and K must all be at least 1");
    TORCH_CHECK(a.size(1) % 16 == 0, "K must be a multiple of 16, got K = ", a.size(1));
    TORCH_CHECK(sa.dim() == 1 && sa.size(0) == a.size(0), "sa must be one-dimensional with M = ", a.size(0), " values");
    TORCH_CHECK(sb.dim() == 1 && sb.size(0) == b.size(0), "sb must be one-dimensional with N = ", b.size(0), " values");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == a.size(0) && out.size(1) == b.size(0),
                "out must be M x N = ", a.size(0), " x ", b.size(0));
    TORCH_CHECK(a.numel() <= std::numeric_limits<int>::max() && b.numel() <= std::numeric_limits<int>::max() &&
                out.numel() <= std::numeric_limits<int>::max(),
                "a, b and out must each have at most 2^31 - 1 elements: the int32 kernel ABI");
    TORCH_CHECK(!overlaps(out, a) && !overlaps(out, b) && !overlaps(out, sa) && !overlaps(out, sb),
                "out must not overlap any input");
    TORCH_CHECK(grid_limit == 0, "qmatmul_i8 launches one block per BM x BN tile of out: grid_limit is not supported");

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
    const int64_t tiles_n = (b.size(0) + BN - 1) / BN, tiles_m = (a.size(0) + BM - 1) / BM;
    TORCH_CHECK(tiles_n <= max_x && tiles_m <= max_y, "the grid would be ", tiles_n, " x ", tiles_m,
                " blocks (BN = ", BN, ", BM = ", BM, "), more than this GPU's ", max_x, " x ", max_y,
                ": use a larger tile");
}

torch::Tensor launch(torch::Tensor a, torch::Tensor b, torch::Tensor sa, torch::Tensor sb, torch::Tensor out,
                     int64_t block, int64_t grid_limit) {
    // Recheck tensor metadata because callers may resize/rebind tensors after prepare().
    validate(a, b, sa, sb, out, block, grid_limit);
    const c10::cuda::CUDAGuard guard(a.device());
    const int M = static_cast<int>(a.size(0)), K = static_cast<int>(a.size(1)), N = static_cast<int>(b.size(0));
    const auto stream = c10::hip::getCurrentHIPStream(a.get_device()).stream();
    const dim3 grid(static_cast<unsigned int>((int64_t{N} + BN - 1) / BN),
                    static_cast<unsigned int>((int64_t{M} + BM - 1) / BM));
    hipLaunchKernelGGL(__HELLO_GPU_KERNEL_ENTRY__, grid, dim3(static_cast<unsigned int>(block)), 0, stream,
                       a.data_ptr<int8_t>(), b.data_ptr<int8_t>(), sa.data_ptr<float>(), sb.data_ptr<float>(),
                       reinterpret_cast<_Float16*>(out.data_ptr<at::Half>()), M, N, K);
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "HIP kernel launch failed: ", hipGetErrorString(status));
    return out;
}
