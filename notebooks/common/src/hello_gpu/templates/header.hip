
#include <torch/extension.h>
#include <c10/hip/HIPGuard.h>
#if __has_include(<ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>)
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>  // PyTorch 2.9: HIPGuardMasqueradingAsCUDA lives here
#endif
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <limits>
