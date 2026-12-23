
#line 1 "hello_gpu_matmul_f16_helpers"
// matmul_f16 自带的两个向量类型：wave32 的一条 16 × 16 × 16 WMMA 里，一个 lane 拿 A（或 B）的 8 个 FP16，
// 拿 C（或 D）的 8 个 FP32（RDNA4 ISA 7.12.2 节）。__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 收的就是它们。
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));
