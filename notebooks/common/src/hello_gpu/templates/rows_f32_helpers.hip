
#line 1 "hello_gpu_rows_f32_helpers"
// rows_f32 自带的两个组内合并，写法同 2-8 的 block_sum：先在 wave 内交换寄存器，再经 LDS 合几个 wave。
// 多了一步：合好的数，组里每个线程都拿到一份。组里每个线程都要调用（里面有 __syncthreads()）；
// blockDim.x 要是 wave 大小的整数倍，rows_f32 在启动前查过。
__device__ float block_max(float v) {
    __shared__ float waves[32];  // 每个 wave 一格：一组最多 1024 个线程，wave 至少 32 个一队
    for (int d = warpSize / 2; d > 0; d /= 2) v = fmaxf(v, __shfl_xor(v, d));  // 两两交换：每个 lane 都拿到整个 wave 的
    if (threadIdx.x % warpSize == 0) waves[threadIdx.x / warpSize] = v;
    __syncthreads();  // 等每个 wave 都放好
    v = waves[0];
    for (int w = 1; w < blockDim.x / warpSize; ++w) v = fmaxf(v, waves[w]);  // 每个线程都按同样的顺序合一遍
    __syncthreads();  // 都读完了，下一次调用才能改写 waves
    return v;
}

__device__ float block_sum(float v) {
    __shared__ float waves[32];
    for (int d = warpSize / 2; d > 0; d /= 2) v += __shfl_xor(v, d);
    if (threadIdx.x % warpSize == 0) waves[threadIdx.x / warpSize] = v;
    __syncthreads();
    v = waves[0];
    for (int w = 1; w < blockDim.x / warpSize; ++w) v += waves[w];  // 顺序一样，每个线程拿到的和逐位相同
    __syncthreads();
    return v;
}
