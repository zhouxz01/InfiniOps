"""Single-stage zero-scratch GEMV (M=1) and Skinny-GEMM (M=16, 32) for BI-V150.

Input layout and formula:
  - a:   [M, K] BF16/FP16 row-major (stride(-1) == 1)
  - w:   [N, K] BF16/FP16 contiguous along K (w_s0 % 16 == 0; corresponds to
         B[K, N] with strides [1, w_s0] when !trans_b, or B[N, K] row-major
         when trans_b)
  - out: [M, N] BF16/FP16 row-major (stride(-1) == 1)
  - Computes Y = alpha * (A @ W^T) in FP32 accumulation without Split-K
    scratch:
      * gemv_1row (M=1): declarative 1 CTA/row, BK=256, nw=1, ns=1.
      * gemm_m16_k{K} (M=16): BN=64, BK=128, nw=4, ns=1, CoreX SME 128-bit DMA.
      * gemm_m32_k{K} (M=32): BN=64, BK=128, nw=4, ns=1, CoreX SME 128-bit DMA.
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec

SME_K_STRIDES = (1792, 3584, 9472)


def _make_tensor(shape, dtype):
    return nt.Tensor(shape=shape, dtype=dtype, other=0)


def _gemv_1row_layout(a, w, alpha, out):
    return (
        a.tile((1, 256)).tile((1, -1)),
        w.tile((1, 256)).tile((1, -1)),
        alpha,
        out.tile((1, 1)),
    )


def _gemv_1row_app(a, w, alpha, out):
    acc = ntl.zeros((1, 256), dtype=ntl.float32)
    for i in range(0, w.shape[1]):
        acc += w[0, i].to(ntl.float32) * a[0, i].to(ntl.float32)
    out = (ntl.sum(acc, axis=1)[:, None] * alpha).to(out.dtype)


def _make_skinny_layout(bm: int):
    def _layout(a, w, k_tiles, a_s0, w_s0, alpha, out):
        def tiled(tensor):
            tiled_t = tensor.tile((1, bm, 64))
            tiled_t.dtype = tiled_t.dtype.squeeze(0)
            return tiled_t

        return (
            tiled(a),
            tiled(w),
            k_tiles,
            a_s0,
            w_s0,
            alpha,
            tiled(out),
        )

    return _layout


def _gemm_m16_app(a, w, k_tiles, a_s0, w_s0, alpha, out):
    pid = ntl.program_id(0)
    ms = ntl.arange(0, 16)
    ns = pid * 64 + ntl.arange(0, 64)
    ks = ntl.arange(0, 128)
    acc = ntl.zeros((16, 64), dtype=ntl.float32)
    a_base = a.source.data_ptr() + ms[:, None] * a_s0
    w_base = w.source.data_ptr() + ns[None, :] * w_s0
    for tile_idx in range(0, k_tiles):
        ko = tile_idx * 128 + ks
        a_tile = ntl.load(a_base + ko[None, :])
        w_t = ntl.load(w_base + ko[:, None])
        acc = acc + ntl.dot(a_tile, w_t)
    out = (acc * alpha).to(out.dtype)


def _gemm_m32_app(a, w, k_tiles, a_s0, w_s0, alpha, out):
    pid = ntl.program_id(0)
    ms = ntl.arange(0, 32)
    ns = pid * 64 + ntl.arange(0, 64)
    ks = ntl.arange(0, 128)
    acc = ntl.zeros((32, 64), dtype=ntl.float32)
    a_base = a.source.data_ptr() + ms[:, None] * a_s0
    w_base = w.source.data_ptr() + ns[None, :] * w_s0
    for tile_idx in range(0, k_tiles):
        ko = tile_idx * 128 + ks
        a_tile = ntl.load(a_base + ko[None, :])
        w_t = ntl.load(w_base + ko[:, None])
        acc = acc + ntl.dot(a_tile, w_t)
    out = (acc * alpha).to(out.dtype)


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return BF16/FP16 single-stage GEMV (M=1) and SME GEMM (M=16, 32) specs."""
    c1_sym = nt.Tensor(1).shape[0]
    m_sym = nt.Tensor(1).shape[0]
    n_sym = nt.Tensor(1).shape[0]
    k_sym = nt.Tensor(1).shape[0]

    gemv_const = {(0, 0): 0, (0, 1): 1, (1, 1): 1, (3, 0): 1, (3, 1): 1}
    gemv_div = {
        (0, "sizes", 1): 16,
        (1, "sizes", 1): 16,
        (1, "strides", 0): 16,
    }
    gemv_constexpr = {(3, "sizes", 1): 1}

    skinny_const = {
        (0, 0): 0,
        (0, 1): 0,
        (0, 2): 0,
        (1, 0): 0,
        (1, 1): 0,
        (1, 2): 0,
        (6, 0): 0,
        (6, 2): 1,
    }
    skinny_div = {(6, "strides", 1): 16}

    specs = []
    for nt_dtype, suffix in dtypes:
        specs.append(
            KernelSpec(
                name=f"{prefix}_gemv_1row_{suffix}",
                layout=_gemv_1row_layout,
                application=_gemv_1row_app,
                tensors=(
                    _make_tensor((n_sym, k_sym), nt_dtype),
                    _make_tensor((n_sym, k_sym), nt_dtype),
                    _make_tensor((), nt.float32),
                    _make_tensor((n_sym, c1_sym), nt_dtype),
                ),
                block=256,
                num_warps=1,
                num_stages=1,
                const_strides=gemv_const,
                aligned_inputs=(0, 1, 3),
                divisible_by=gemv_div,
                constexpr_params=gemv_constexpr,
            )
        )
        skinny_tensors = (
            _make_tensor((c1_sym, m_sym, n_sym), nt_dtype),
            _make_tensor((c1_sym, m_sym, n_sym), nt_dtype),
            _make_tensor((), nt.int64),
            _make_tensor((), nt.int64),
            _make_tensor((), nt.int64),
            _make_tensor((), nt.float32),
            _make_tensor((c1_sym, m_sym, n_sym), nt_dtype),
        )
        for m_val, app in ((16, _gemm_m16_app), (32, _gemm_m32_app)):
            layout = _make_skinny_layout(m_val)
            for k_stride in SME_K_STRIDES:
                specs.append(
                    KernelSpec(
                        name=f"{prefix}_gemm_m{m_val}_k{k_stride}_{suffix}",
                        layout=layout,
                        application=app,
                        tensors=skinny_tensors,
                        block=128,
                        num_warps=4,
                        num_stages=1,
                        const_strides=skinny_const,
                        aligned_inputs=(0, 1, 6),
                        divisible_by=skinny_div,
                        constexpr_params={(0, "sizes", 0): 1},
                    )
                )
    return specs
