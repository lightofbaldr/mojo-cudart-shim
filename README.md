# mojo-cudart-shim

A small, pure-Mojo `LD_PRELOAD` library that caps the GPU memory reported
by the CUDA Runtime and Driver APIs. Built for MAX Engine on unified-
memory hosts (NVIDIA Grace-Blackwell / DGX Spark), where the real total
includes system RAM and a naive consumer will try to allocate the whole
pool.

Three symbols are intercepted, matching the C ABI exactly:

| Symbol                | API         | Behavior                                    |
|-----------------------|-------------|---------------------------------------------|
| `cudaMemGetInfo`      | Runtime     | Caps total; scales free proportionally.     |
| `cuMemGetInfo_v2`     | Driver      | Same. (This is the one MAX Engine uses.)    |
| `cuDeviceTotalMem_v2` | Driver      | Caps total only.                            |

When `CUDA_MEMORY_CAP_GB` is set, the shim looks up the real symbol via
`dlsym(RTLD_NEXT, …)`, calls it, and rewrites the result before handing
it back to the caller. When no cap is configured, it falls through with
no observable change.

## Build

Tested on Mojo `1.0.0b2`.

```bash
pixi run build
# → build/libcudart-shim.so   (~80 KB on linux-aarch64)
```

## Use

```bash
CUDA_MEMORY_CAP_GB=16 LD_PRELOAD=./build/libcudart-shim.so max generate ...
```

| Env var                       | Meaning                                                                                    |
|-------------------------------|--------------------------------------------------------------------------------------------|
| `CUDA_MEMORY_CAP_GB=N`        | Cap reported memory to N GiB.                                                              |
| `NVML_UNIFIED_MEMORY_CAP_GB`  | Alias, for compatibility with the original C shim's spelling.                              |
| `CUDA_SHIM_DEBUG=1`           | Print each interception decision to stderr.                                                |

## Smoke test

A small test harness exercises the interception end-to-end without
needing a real CUDA install. It links a stub `libfake_cudart.so` which
exports a `cudaMemGetInfo` that always reports 128 GiB / 100 GiB; then
the test program calls that symbol through the PLT, just like a real
CUDA consumer would.

```bash
# Build harness:
cc -shared -fPIC -o tests/libfake_cudart.so tests/fake_cudart.c
cc -o tests/smoke_intercept tests/smoke_intercept.c \
       -L./tests -lfake_cudart -Wl,-rpath,'$ORIGIN'

# Run:
./tests/smoke_intercept
#   total=131072 MB free=102400 MB

LD_PRELOAD=./build/libcudart-shim.so ./tests/smoke_intercept
#   total=131072 MB free=102400 MB        (no cap → pass-through)

CUDA_MEMORY_CAP_GB=16 LD_PRELOAD=./build/libcudart-shim.so ./tests/smoke_intercept
#   total=16384 MB free=12800 MB          (capped to 16 GiB, free scaled)

CUDA_MEMORY_CAP_GB=4 CUDA_SHIM_DEBUG=1 LD_PRELOAD=./build/libcudart-shim.so ./tests/smoke_intercept
#   [CUDA-SHIM] cudaMemGetInfo capped: total 131072 -> 4096 MB, free 102400 -> 3200 MB
#   total=4096 MB free=3200 MB
```

## Design notes

### No module-level state

Mojo 1.0 does not allow module-level mutable variables, so the shim
cannot cache the real function pointers between calls the way the C
original does. Instead, every intercepted call resolves the real symbol
via `dlsym(RTLD_NEXT, …)` and re-reads the cap env var. Once `libdl`'s
internal hash is warm, dlsym is cheap (≈100 ns), and these interceptors
are not called per-allocation — MAX hits them a small constant number of
times during workspace sizing — so the overhead is in noise.

### Float64 ratio, not integer cross-product

The C original computes `(free * cap) / orig_total` directly. For
realistic GPU sizes this overflows `size_t` — e.g. 100 GiB × 16 GiB
exceeds 2⁶⁴. The Mojo port computes the ratio in `Float64` first
(53-bit mantissa, plenty for byte counts up to ~9 PB) and applies it as
a separate multiplication.

### What's not in v0.1

* **`dlsym` interception.** The C shim also exports a `dlsym` override
  so it survives MAX's direct `dlopen("libcuda.so.1") + dlsym(…)` lookup
  pattern that bypasses LD_PRELOAD-based symbol resolution. That
  requires a `dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34")` bootstrap to
  escape our own override without infinite recursion. Queued for v0.2.

* **Allocation tracking** (`cudaMalloc` / `cuMemAlloc_v2` hard cap).
  The v1 of the C shim shipped without these too; the cap query is
  what MAX actually uses for workspace sizing. Queued for v0.2.

## Relationship to the C version

The C version lives at
an internal predecessor project (`nvml-unified-shim`) and remains supported.
This Mojo port targets the same problem and exports the same three
symbols with the same ABI; the two are drop-in interchangeable on the
runtime/driver-API path. Pick whichever you prefer — the Mojo build is
a "look how much Mojo we have" demonstration for the
[Modular OSS grant](https://www.modular.com/blog/oss-grants) program
and a different shape from our other Mojo OSS work
(`mojo-http`, which is a server). This is a library interposer.

## License

Apache-2.0. See `LICENSE`.
