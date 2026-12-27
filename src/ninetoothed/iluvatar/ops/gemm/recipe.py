"""Single-stage zero-scratch GEMV (M=1) and Skinny-GEMM (M=16) for BI-V150.

Input layout and formula:
  - a:   [M, K] BF16/FP16 row-major (stride(-1) == 1)
  - w:   [N, K] BF16/FP16 contiguous along K (w_s0 % 16 == 0; corresponds to
         B[K, N] with strides [1, w_s0] when !trans_b, or B[N, K] row-major
         when trans_b)
  - out: [M, N] BF16/FP16 row-major (stride(-1) == 1)
  - Computes Y = alpha * (A @ W^T) in FP32 accumulation without Split-K
    scratch:
      * gemv_1row (M=1): 1 CTA/row, BK=256, nw=1, ns=1 (570-749 GB/s).
      * gemm_m16_k{K} (M=16): BN=64, BK=128, nw=4, CoreX SME 128-bit DMA loads
        keyed by exact row stride K in {1024, 1536, 4352, 5120}.
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec

M16_K_CONFIGS = (
    (1024, 1),
    (1536, 1),
    (4352, 1),
    (5120, 2),
)


def _t1(dtype):
    return nt.Tensor(1, dtype=dtype)


def _s64():
    return nt.Tensor(0, dtype=nt.int64)


def _sf32():
    return nt.Tensor(0, dtype=nt.float32)


def gemv_1row_layout(a, w, out, k_dim, w_s0, alpha):
    return (
        a.tile((1,)),
        w.tile((1,)),
        out.tile((1,)),
        k_dim,
        w_s0,
        alpha,
    )


def gemv_1row_app(a, w, out, k_dim, w_s0, alpha):
    row = ntl.program_id(0)
    ks = ntl.arange(0, 256)
    total_tiles = k_dim // 256
    acc = ntl.zeros((256,), dtype=ntl.float32)
    a_base = a.source.data_ptr()
    w_row = w.source.data_ptr() + row * w_s0
    for tile_idx in range(0, total_tiles):
        ko = tile_idx * 256 + ks
        a_vec = ntl.load(a_base + ko).to(ntl.float32)
        w_vec = ntl.load(w_row + ko).to(ntl.float32)
        acc = acc + w_vec * a_vec
    val = (ntl.sum(acc, 0) * alpha).to(out.dtype)
    ntl.store(out.source.data_ptr() + row, val)


def gemm_m16_layout(a, w, out, k_dim, a_s0, w_s0, y_s0, alpha):
    return (
        a.tile((1,)),
        w.tile((1,)),
        out.tile((1,)),
        k_dim,
        a_s0,
        w_s0,
        y_s0,
        alpha,
    )


def gemm_m16_app(a, w, out, k_dim, a_s0, w_s0, y_s0, alpha):
    pid = ntl.program_id(0)
    ms = ntl.arange(0, 16)
    ns = pid * 64 + ntl.arange(0, 64)
    ks = ntl.arange(0, 128)
    total_tiles = k_dim // 128
    acc = ntl.zeros((16, 64), dtype=ntl.float32)
    a_base = a.source.data_ptr() + ms[:, None] * a_s0
    w_base = w.source.data_ptr() + ns[:, None] * w_s0
    for tile_idx in range(0, total_tiles):
        ko = tile_idx * 128 + ks
        a_tile = ntl.load(a_base + ko[None, :])
        w_tile = ntl.load(w_base + ko[None, :])
        acc = acc + ntl.dot(a_tile, ntl.transpose(w_tile))
    val = (acc * alpha).to(out.dtype)
    ntl.store(out.source.data_ptr() + ms[:, None] * y_s0 + ns[None, :], val)


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return BF16/FP16 single-stage GEMV (M=1) and SME GEMM (M=16) specs."""
    specs = []
    for nt_dtype, suffix in dtypes:
        specs.append(
            KernelSpec(
                name=f"{prefix}_gemv_1row_{suffix}",
                layout=gemv_1row_layout,
                application=gemv_1row_app,
                tensors=(
                    _t1(nt_dtype),
                    _t1(nt_dtype),
                    _t1(nt_dtype),
                    _s64(),
                    _s64(),
                    _sf32(),
                ),
                num_warps=1,
                num_stages=1,
                aligned_inputs=(0, 1, 2),
                divisible_by={3: 16, 4: 16},
            )
        )
        for k_stride, num_stages in M16_K_CONFIGS:
            specs.append(
                KernelSpec(
                    name=f"{prefix}_gemm_m16_k{k_stride}_{suffix}",
                    layout=gemm_m16_layout,
                    application=gemm_m16_app,
                    tensors=(
                        _t1(nt_dtype),
                        _t1(nt_dtype),
                        _t1(nt_dtype),
                        _s64(),
                        _s64(),
                        _s64(),
                        _s64(),
                        _sf32(),
                    ),
                    num_warps=4,
                    num_stages=num_stages,
                    aligned_inputs=(0, 1, 2),
                    divisible_by={3: 16, 4: 16, 5: 16, 6: 16},
                )
            )
    return specs
