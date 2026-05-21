"""
mojo-cudart-shim — Pure-Mojo CUDA-runtime memory-cap LD_PRELOAD interceptor.

Replaces the C shim at ../nvml-unified-shim/src/cuda_shim.c with an equivalent
pure-Mojo build. Intercepts the GPU-memory query calls that MAX Engine (and
anything else calling into libcudart / libcuda) uses to size its workspace,
and reports a capped value so callers don't try to allocate the full unified-
memory pool on Grace-Blackwell / DGX Spark hosts.

Three symbols are exported with C linkage, matching the real ABI exactly so
the dynamic linker can substitute them at LD_PRELOAD time:

    cudaMemGetInfo       — CUDA Runtime API
    cuMemGetInfo_v2      — CUDA Driver API (this is the one MAX uses)
    cuDeviceTotalMem_v2  — CUDA Driver API device-total-memory

Build:
    pixi run build

Use:
    CUDA_MEMORY_CAP_GB=16 LD_PRELOAD=./build/libcudart-shim.so <program>

Environment:
    CUDA_MEMORY_CAP_GB         Cap reported memory to this many GiB.
    NVML_UNIFIED_MEMORY_CAP_GB Fallback name, same meaning. (Compatibility
                               with the original C shim's env-var spelling.)
    CUDA_SHIM_DEBUG=1          Print interception decisions to stderr.

Mojo 1.0 design note
--------------------
Mojo 1.0 does not allow module-level mutable variables, so we can't cache
the real function pointers between calls the way the C shim does. Instead
we resolve them via dlsym(RTLD_NEXT, ...) on every intercepted call. dlsym
walks an in-memory hash table once libdl's internal cache is warm, so the
per-call cost is small relative to the underlying CUDA call. These three
interceptors are not on a hot allocation path — they're called by MAX once
during workspace sizing — so the overhead is in noise.

What's intentionally NOT in v0.1
--------------------------------
The C shim also intercepts `dlsym` itself, so it survives MAX's direct
dlopen("libcuda.so.1") + dlsym(handle, "cuMemGetInfo_v2") lookup pattern that
bypasses LD_PRELOAD-based symbol resolution. That requires the dlvsym-with-
glibc-version bootstrap trick to escape our own override without infinite
recursion, and is queued for v0.2. v0.1 covers the larger universe of
callers that go through normal dynamic-linker symbol resolution.

Allocation tracking (cudaMalloc / cuMemAlloc_v2 hard cap) is also queued for
v0.2 — the v1 of the C shim shipped without it for the same reason, then
added it later as a hardening pass.
"""

from std.ffi import external_call
from std.memory import UnsafePointer
from std.os.env import getenv

# --------------------------------------------------------------------------
# Type aliases — keep the C ABI explicit so the Mojo source reads close to
# the C signatures it's replacing.
# --------------------------------------------------------------------------

# size_t is a 64-bit unsigned integer on the platforms we support
# (linux-aarch64 / linux-x86_64). We expose it as UInt64 throughout.
alias size_t = UInt64

# CUDA result codes — Int32 for both runtime and driver API. We don't need
# to enumerate them; we only care whether a call succeeded (== 0).
alias cudaError_t = Int32
alias CUresult = Int32

alias cudaSuccess: cudaError_t = 0
alias cudaErrorUnknown: cudaError_t = 30
alias CUDA_SUCCESS: CUresult = 0
alias CUDA_ERROR_UNKNOWN: CUresult = 999

# CUdevice is an opaque integer handle (typedef int).
alias CUdevice = Int32

# Function-pointer aliases for the three symbols we intercept. Spell out the
# exact C ABI Mojo will see when calling through a dlsym'd pointer.
alias RealCudaMemGetInfoFn = def (
    UnsafePointer[size_t, MutAnyOrigin],
    UnsafePointer[size_t, MutAnyOrigin],
) thin abi("C") -> cudaError_t

alias RealCuMemGetInfoFn = def (
    UnsafePointer[size_t, MutAnyOrigin],
    UnsafePointer[size_t, MutAnyOrigin],
) thin abi("C") -> CUresult

alias RealCuDeviceTotalMemFn = def (
    UnsafePointer[size_t, MutAnyOrigin],
    CUdevice,
) thin abi("C") -> CUresult


# --------------------------------------------------------------------------
# RTLD_NEXT sentinel.
# On glibc, RTLD_NEXT is the magic handle ((void *)-1) that tells dlsym
# "skip the current object's symbol table and look for the next definition
# in load order." That's the right escape hatch for an LD_PRELOAD shim
# that wants to call the original implementation.
# --------------------------------------------------------------------------

def _rtld_next() -> UnsafePointer[NoneType, MutAnyOrigin]:
    return UnsafePointer[NoneType, MutAnyOrigin](unsafe_from_address=-1)


# --------------------------------------------------------------------------
# Env helpers — re-read on every call. getenv is process-local and cheap.
# --------------------------------------------------------------------------

def _memory_cap_bytes() -> size_t:
    """Return the configured memory cap in bytes, or 0 if not set/invalid."""
    var cap_str = getenv("CUDA_MEMORY_CAP_GB")
    if len(cap_str) == 0:
        cap_str = getenv("NVML_UNIFIED_MEMORY_CAP_GB")
    if len(cap_str) == 0:
        return 0
    try:
        var cap_gb = atol(cap_str)
        if cap_gb <= 0:
            return 0
        return size_t(cap_gb) * 1024 * 1024 * 1024
    except:
        return 0


def _debug_enabled() -> Bool:
    return len(getenv("CUDA_SHIM_DEBUG")) > 0


# --------------------------------------------------------------------------
# dlsym wrapper — RTLD_NEXT lookup, returns raw address as Int.
# Returns 0 if the symbol isn't found (which is the natural "is null" check
# since dlsym returns NULL on lookup failure).
# --------------------------------------------------------------------------

def _resolve_real(name: StringSlice) -> Int:
    var raw = external_call[
        "dlsym", UnsafePointer[NoneType, MutAnyOrigin]
    ](_rtld_next(), name.unsafe_ptr())
    return Int(raw)


# --------------------------------------------------------------------------
# Cap application — shared between the runtime-API and driver-API paths.
# We cap *total* first, then scale *free* proportionally and clamp it to
# the new total. Matches the C shim's behavior.
# --------------------------------------------------------------------------

def _apply_cap(
    free_ptr: UnsafePointer[size_t, MutAnyOrigin],
    total_ptr: UnsafePointer[size_t, MutAnyOrigin],
    cap: size_t,
) -> Bool:
    """Returns True if we modified the values, False if we passed through."""
    if cap == 0:
        return False

    var orig_total = total_ptr[]
    var orig_free = free_ptr[]

    if orig_total <= cap:
        return False

    total_ptr[] = cap

    # Scale free proportionally to the cap. Compute the ratio in Float64 to
    # avoid the UInt64 overflow we hit when orig_free * cap exceeds 2**64
    # (which happens for realistic GPU sizes — e.g. 100 GiB * 16 GiB overflows).
    # Float64 has 53 bits of mantissa, plenty for byte counts up to ~9 PB.
    var ratio = Float64(cap) / Float64(orig_total)
    var new_free = size_t(Float64(orig_free) * ratio)
    if new_free > cap:
        new_free = cap
    free_ptr[] = new_free

    return True


# --------------------------------------------------------------------------
# The three intercepted symbols.
#
# `@export` emits each function with C linkage under its Mojo name, so the
# dynamic linker resolves `cudaMemGetInfo` etc. against our shim first when
# this .so is in LD_PRELOAD.
# --------------------------------------------------------------------------

@export
def cudaMemGetInfo(
    free_ptr: UnsafePointer[size_t, MutAnyOrigin],
    total_ptr: UnsafePointer[size_t, MutAnyOrigin],
) -> cudaError_t:
    var real_addr = _resolve_real("cudaMemGetInfo")
    if real_addr == 0:
        return cudaErrorUnknown

    # Reconstruct the function pointer from the address and call it.
    var fn_ptr = UnsafePointer(to=real_addr).bitcast[
        RealCudaMemGetInfoFn
    ]()[]
    var ret = fn_ptr(free_ptr, total_ptr)

    if ret == cudaSuccess:
        var cap = _memory_cap_bytes()
        var orig_total_mb = total_ptr[] // (1024 * 1024)
        var orig_free_mb = free_ptr[] // (1024 * 1024)
        var modified = _apply_cap(free_ptr, total_ptr, cap)
        if _debug_enabled():
            if modified:
                print(
                    "[CUDA-SHIM] cudaMemGetInfo capped: total",
                    orig_total_mb,
                    "->",
                    total_ptr[] // (1024 * 1024),
                    "MB, free",
                    orig_free_mb,
                    "->",
                    free_ptr[] // (1024 * 1024),
                    "MB",
                )
            else:
                print(
                    "[CUDA-SHIM] cudaMemGetInfo uncapped: total=",
                    orig_total_mb,
                    "MB free=",
                    orig_free_mb,
                    "MB",
                )

    return ret


@export
def cuMemGetInfo_v2(
    free_ptr: UnsafePointer[size_t, MutAnyOrigin],
    total_ptr: UnsafePointer[size_t, MutAnyOrigin],
) -> CUresult:
    var real_addr = _resolve_real("cuMemGetInfo_v2")
    if real_addr == 0:
        return CUDA_ERROR_UNKNOWN

    var fn_ptr = UnsafePointer(to=real_addr).bitcast[
        RealCuMemGetInfoFn
    ]()[]
    var ret = fn_ptr(free_ptr, total_ptr)

    if ret == CUDA_SUCCESS:
        var cap = _memory_cap_bytes()
        var orig_total_mb = total_ptr[] // (1024 * 1024)
        var orig_free_mb = free_ptr[] // (1024 * 1024)
        var modified = _apply_cap(free_ptr, total_ptr, cap)
        if _debug_enabled():
            if modified:
                print(
                    "[CUDA-SHIM] cuMemGetInfo_v2 capped: total",
                    orig_total_mb,
                    "->",
                    total_ptr[] // (1024 * 1024),
                    "MB, free",
                    orig_free_mb,
                    "->",
                    free_ptr[] // (1024 * 1024),
                    "MB",
                )
            else:
                print(
                    "[CUDA-SHIM] cuMemGetInfo_v2 uncapped: total=",
                    orig_total_mb,
                    "MB free=",
                    orig_free_mb,
                    "MB",
                )

    return ret


@export
def cuDeviceTotalMem_v2(
    bytes_ptr: UnsafePointer[size_t, MutAnyOrigin],
    dev: CUdevice,
) -> CUresult:
    var real_addr = _resolve_real("cuDeviceTotalMem_v2")
    if real_addr == 0:
        return CUDA_ERROR_UNKNOWN

    var fn_ptr = UnsafePointer(to=real_addr).bitcast[
        RealCuDeviceTotalMemFn
    ]()[]
    var ret = fn_ptr(bytes_ptr, dev)

    if ret == CUDA_SUCCESS:
        var cap = _memory_cap_bytes()
        if cap > 0 and bytes_ptr[] > cap:
            var orig = bytes_ptr[]
            bytes_ptr[] = cap
            if _debug_enabled():
                print(
                    "[CUDA-SHIM] cuDeviceTotalMem_v2 capped:",
                    orig // (1024 * 1024),
                    "->",
                    cap // (1024 * 1024),
                    "MB",
                )

    return ret
