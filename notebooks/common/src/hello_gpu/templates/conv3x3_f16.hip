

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

// conv3x3_f16: a 3 x 3 convolution with stride 1 and one ring of zero padding, so out is as large as x, all FP16 and
// channels-last. x is (N, H, W, C), w is (K, 3, 3, C) and out is (N, H, W, K):
// out[n][p][q][k] = sum over r, s, c of x[n][p + r - 1][q + s - 1][c] * w[k][r][s][c], with x read as 0 outside the image.
// As a matrix product the output pixels (n, p, q) are the M = N * H * W rows and the output channels the K columns, so
// block (x, y) writes the BM x BN tile of out that starts at output pixel y * BM and output channel x * BN: the grid is
// ceil(K / BN) x ceil(N * H * W / BM); BM and BN are the constexpr ints of the kernel source. The kernel gets
// (x, w, out, N, H, W, C, K). Each block has `block` threads in one dimension; the tiles decide the grid, so a positive
// grid_limit is rejected.
static_assert(BM > 0 && BN > 0, "conv3x3_f16: the kernel source must define constexpr int BM and BN, the output pixels and output channels one block writes");

void validate(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t block, int64_t grid_limit) {
    check_tensor(x, "x");
    check_tensor(w, "w");
    check_tensor(out, "out");
    TORCH_CHECK(x.device() == w.device() && x.device() == out.device(), "x, w and out must be on the same GPU");
    TORCH_CHECK(x.dim() == 4, "x must be (N, H, W, C): channels-last images");
    TORCH_CHECK(w.dim() == 4 && w.size(1) == 3 && w.size(2) == 3 && w.size(3) == x.size(3),
                "w must be (K, 3, 3, C) with the C = ", x.size(3), " channels of x");
    TORCH_CHECK(x.numel() > 0 && w.numel() > 0, "N, H, W, C and K must all be at least 1");
    TORCH_CHECK(out.dim() == 4 && out.size(0) == x.size(0) && out.size(1) == x.size(1) && out.size(2) == x.size(2) &&
                out.size(3) == w.size(0), "out must be (N, H, W, K) = (", x.size(0), ", ", x.size(1), ", ",
                x.size(2), ", ", w.size(0), ")");
    TORCH_CHECK(x.numel() <= std::numeric_limits<int>::max() && w.numel() <= std::numeric_limits<int>::max() &&
                out.numel() <= std::numeric_limits<int>::max(),
                "x, w and out must each have at most 2^31 - 1 elements: the int32 kernel ABI");
    TORCH_CHECK(!overlaps(out, x) && !overlaps(out, w), "out must not overlap either input");
    TORCH_CHECK(grid_limit == 0, "conv3x3_f16 launches one block per BM x BN tile of out: grid_limit is not supported");

    // ROCm PyTorch keeps the public CUDA namespace in HIPGuard.h.
    const c10::cuda::CUDAGuard guard(x.device());
    int max_threads = 0;
    auto status = hipDeviceGetAttribute(&max_threads, hipDeviceAttributeMaxThreadsPerBlock, x.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    TORCH_CHECK(block > 0 && block <= max_threads,
                "block must be between 1 and ", max_threads, " on this GPU");
    int max_x = 0, max_y = 0;
    status = hipDeviceGetAttribute(&max_x, hipDeviceAttributeMaxGridDimX, x.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    status = hipDeviceGetAttribute(&max_y, hipDeviceAttributeMaxGridDimY, x.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    const int64_t pixels = x.size(0) * x.size(1) * x.size(2);
    const int64_t tiles_k = (w.size(0) + BN - 1) / BN, tiles_m = (pixels + BM - 1) / BM;
    TORCH_CHECK(tiles_k <= max_x && tiles_m <= max_y, "the grid would be ", tiles_k, " x ", tiles_m,
                " blocks (BN = ", BN, ", BM = ", BM, "), more than this GPU's ", max_x, " x ", max_y,
                ": use a larger tile");
}

torch::Tensor launch(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t block, int64_t grid_limit) {
    // Recheck tensor metadata because callers may resize/rebind tensors after prepare().
    validate(x, w, out, block, grid_limit);
    const c10::cuda::CUDAGuard guard(x.device());
    const int N = static_cast<int>(x.size(0)), H = static_cast<int>(x.size(1)), W = static_cast<int>(x.size(2));
    const int C = static_cast<int>(x.size(3)), K = static_cast<int>(w.size(0));
    const auto stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    const dim3 grid(static_cast<unsigned int>((int64_t{K} + BN - 1) / BN),
                    static_cast<unsigned int>((int64_t{N} * H * W + BM - 1) / BM));
    hipLaunchKernelGGL(__HELLO_GPU_KERNEL_ENTRY__, grid, dim3(static_cast<unsigned int>(block)), 0, stream,
                       reinterpret_cast<const _Float16*>(x.data_ptr<at::Half>()),
                       reinterpret_cast<const _Float16*>(w.data_ptr<at::Half>()),
                       reinterpret_cast<_Float16*>(out.data_ptr<at::Half>()), N, H, W, C, K);
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "HIP kernel launch failed: ", hipGetErrorString(status));
    return out;
}
