
#line 1 "hello_gpu_topk_f32_helpers"
// topk_f32 自带的组内求最大值和它的位置，写法同 block_max：先在 wave 内两两交换，再经 LDS 合几个 wave，
// 组里每个线程都拿到一份。合的是（数，列号）一对，两对里挑一对：数大的赢，一样大时列号小的赢。
// 这条规矩和谁先跟谁比无关，所以组里每个线程拿到的逐位相同。组里每个线程都要调用（里面有 __syncthreads()）；
// blockDim.x 要是 wave 大小的整数倍，topk_f32 在启动前查过。
__device__ void block_argmax(float& v, int& i) {
    __shared__ float wave_v[32];  // 每个 wave 一格：一组最多 1024 个线程，wave 至少 32 个一队
    __shared__ int wave_i[32];
    for (int d = warpSize / 2; d > 0; d /= 2) {  // 两两交换：每个 lane 都拿到整个 wave 的那一对
        float other_v = __shfl_xor(v, d);
        int other_i = __shfl_xor(i, d);
        if (other_v > v || (other_v == v && other_i < i)) { v = other_v; i = other_i; }
    }
    if (threadIdx.x % warpSize == 0) { wave_v[threadIdx.x / warpSize] = v; wave_i[threadIdx.x / warpSize] = i; }
    __syncthreads();  // 等每个 wave 都放好
    v = wave_v[0];
    i = wave_i[0];
    for (int w = 1; w < blockDim.x / warpSize; ++w)  // 每个线程都按同样的顺序合一遍
        if (wave_v[w] > v || (wave_v[w] == v && wave_i[w] < i)) { v = wave_v[w]; i = wave_i[w]; }
    __syncthreads();  // 都读完了，下一次调用才能改写 wave_v、wave_i
}
