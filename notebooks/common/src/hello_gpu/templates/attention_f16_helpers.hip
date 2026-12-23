
#line 1 "hello_gpu_attention_f16_helpers"
// attention_f16 自带的：half8、float8 同 matmul_f16，是 wave32 的一条 16 × 16 × 16 WMMA 里一个 lane 拿的那一份
// （A 或 B 的 8 个 FP16，C 或 D 的 8 个 FP32，RDNA4 ISA 7.12.2 节）；wmma(a, b, c) 就是 3-8 的
// __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c)：32 个 lane 一起算 D = A·B + C，编成一条 v_wmma_f32_16x16x16_f16。
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));
__device__ inline float8 wmma(half8 a, half8 b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
