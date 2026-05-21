/*
 * smoke_intercept.c — End-to-end interception smoke test.
 *
 * Calls cudaMemGetInfo as an extern symbol. The compiler emits a PLT call,
 * which the dynamic linker resolves at runtime. Link order: this program
 * links against libfake_cudart.so (which defines the symbol), and at run
 * time we LD_PRELOAD libcudart-shim.so so the shim's override is found
 * first. The shim's `dlsym(RTLD_NEXT, ...)` then walks past itself and
 * lands in libfake_cudart.so to call the "real" function.
 *
 * Build:  cc -o tests/smoke_intercept tests/smoke_intercept.c \
 *             -L./tests -lfake_cudart -Wl,-rpath,'$ORIGIN'
 *
 * Run:    CUDA_MEMORY_CAP_GB=16 LD_PRELOAD=./build/libcudart-shim.so \
 *             ./tests/smoke_intercept
 */

#include <stdio.h>
#include <stddef.h>

typedef int cudaError_t;
#define cudaSuccess 0

/* Declared extern — the linker emits a PLT entry; the dynamic linker
 * resolves it at process startup. This is exactly the call path the
 * real CUDA runtime uses, so this is what we need to test the shim. */
extern cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes);

int main(void) {
    size_t free_bytes = 0, total_bytes = 0;
    cudaError_t ret = cudaMemGetInfo(&free_bytes, &total_bytes);

    if (ret != cudaSuccess) {
        fprintf(stderr, "cudaMemGetInfo failed: %d\n", ret);
        return 1;
    }

    printf("total=%zu MB free=%zu MB\n",
           total_bytes / (1024 * 1024),
           free_bytes  / (1024 * 1024));
    return 0;
}
