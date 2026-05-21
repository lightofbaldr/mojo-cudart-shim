/*
 * fake_cudart.c — A throwaway stub library that pretends to be libcudart.
 *
 * Provides a single symbol, cudaMemGetInfo, which always reports 128 GiB
 * total / 100 GiB free. This stands in for the real CUDA runtime so the
 * smoke test can run anywhere — no NVIDIA driver required.
 *
 * Build:  cc -shared -fPIC -o tests/libfake_cudart.so tests/fake_cudart.c
 */

#include <stddef.h>

typedef int cudaError_t;
#define cudaSuccess 0

cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes) {
    *total_bytes = 128ULL * 1024 * 1024 * 1024;
    *free_bytes  = 100ULL * 1024 * 1024 * 1024;
    return cudaSuccess;
}
