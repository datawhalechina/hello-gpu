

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

// attention_f16: out = softmax(q kᵀ / sqrt(D)) v for every head, all FP16 and contiguous. q and out are (..., N, D),
// k and v are (..., L, D) with the same leading dimensions; the leading dimensions together are the heads, so head h
// starts at q + h * N * D and at k + h * L * D. Block (x, y) handles queries x * BM to x * BM + BM - 1 of head y, so
// the grid is ceil(N / BM) x heads; BM and D are the constexpr ints of the kernel source. The kernel gets
// (q, k, v, out, N, L, scale) with scale = 1 / sqrt(D), the default of F.scaled_dot_product_attention. Each block has
// `block` threads in one dimension; the queries decide the grid, so a positive grid_limit is rejected.
static_assert(BM > 0 && D > 0, "attention_f16: the kernel source must define constexpr int BM, the queries one block handles, and D, the head dimension");

void validate(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out, int64_t block, int64_t grid_limit) {
    check_tensor(q, "q");
    check_tensor(k, "k");
    check_tensor(v, "v");
    check_tensor(out, "out");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && q.device() == out.device(),
                "q, k, v and out must be on the same GPU");
    TORCH_CHECK(q.dim() >= 2 && k.dim() == q.dim() && v.dim() == q.dim(),
                "q is (..., N, D), k and v are (..., L, D): the same number of dimensions, at least 2");
    for (int64_t i = 0; i + 2 < q.dim(); ++i)
        TORCH_CHECK(k.size(i) == q.size(i) && v.size(i) == q.size(i),
                    "q, k and v must have the same leading dimensions (the heads)");
    TORCH_CHECK(q.size(-1) == D && k.size(-1) == D && v.size(-1) == D,
                "the last dimension of q, k and v must be the head dimension D = ", D, " of the kernel source");
    TORCH_CHECK(k.size(-2) == v.size(-2), "k and v must have the same number of keys L");
    TORCH_CHECK(q.numel() > 0 && k.numel() > 0, "N, L and the number of heads must all be at least 1");
    TORCH_CHECK(out.sizes() == q.sizes(), "out must have the same shape as q");
    TORCH_CHECK(q.numel() <= std::numeric_limits<int>::max() && k.numel() <= std::numeric_limits<int>::max(),
                "q, k, v and out must each have at most 2^31 - 1 elements: the int32 kernel ABI");
    TORCH_CHECK(!overlaps(out, q) && !overlaps(out, k) && !overlaps(out, v), "out must not overlap any input");
    TORCH_CHECK(grid_limit == 0, "attention_f16 launches one block per BM queries of each head: grid_limit is not supported");

    // ROCm PyTorch keeps the public CUDA namespace in HIPGuard.h.
    const c10::cuda::CUDAGuard guard(q.device());
    int max_threads = 0;
    auto status = hipDeviceGetAttribute(&max_threads, hipDeviceAttributeMaxThreadsPerBlock, q.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    TORCH_CHECK(block > 0 && block <= max_threads,
                "block must be between 1 and ", max_threads, " on this GPU");
    int max_x = 0, max_y = 0;
    status = hipDeviceGetAttribute(&max_x, hipDeviceAttributeMaxGridDimX, q.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    status = hipDeviceGetAttribute(&max_y, hipDeviceAttributeMaxGridDimY, q.get_device());
    TORCH_CHECK(status == hipSuccess, "Cannot query HIP device: ", hipGetErrorString(status));
    const int64_t tiles = (q.size(-2) + BM - 1) / BM, heads = q.numel() / (q.size(-2) * D);
    TORCH_CHECK(tiles <= max_x && heads <= max_y, "the grid would be ", tiles, " x ", heads, " blocks (BM = ", BM,
                "), more than this GPU's ", max_x, " x ", max_y);
}

torch::Tensor launch(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out, int64_t block,
                     int64_t grid_limit) {
    // Recheck tensor metadata because callers may resize/rebind tensors after prepare().
    validate(q, k, v, out, block, grid_limit);
    const c10::cuda::CUDAGuard guard(q.device());
    const int N = static_cast<int>(q.size(-2)), L = static_cast<int>(k.size(-2));
    const int64_t heads = q.numel() / (int64_t{N} * D);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const auto stream = c10::hip::getCurrentHIPStream(q.get_device()).stream();
    const dim3 grid(static_cast<unsigned int>((int64_t{N} + BM - 1) / BM), static_cast<unsigned int>(heads));
    hipLaunchKernelGGL(__HELLO_GPU_KERNEL_ENTRY__, grid, dim3(static_cast<unsigned int>(block)), 0, stream,
                       reinterpret_cast<const _Float16*>(q.data_ptr<at::Half>()),
                       reinterpret_cast<const _Float16*>(k.data_ptr<at::Half>()),
                       reinterpret_cast<const _Float16*>(v.data_ptr<at::Half>()),
                       reinterpret_cast<_Float16*>(out.data_ptr<at::Half>()), N, L, scale);
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "HIP kernel launch failed: ", hipGetErrorString(status));
    return out;
}
