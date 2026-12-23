
#line 1 "hello_gpu_qmatmul_i8_helpers"
// qmatmul_i8 自带的两个向量类型：wave32 的一条 16 × 16 × 16 IU8 WMMA 里，一个 lane 拿 A（或 B）的 8 个 INT8，按字节顺序
// 装在 2 个 32 位整数里（2 个 VGPR）；拿 C（或 D）的 8 个 INT32（RDNA4 ISA 7.12.2 节）。
// __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(A 有没有符号, A, B 有没有符号, B, C, clamp) 收的就是它们。
typedef int i8x8 __attribute__((ext_vector_type(2)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
