"""Moore Threads S4000 (mp_22, 128-lane warp) single-stage GEMM and ptr_2d SiluAndMul.

Hardware rationale:
1. `gemv_1stage`: single-stage BN=4, BK=512 (`num_warps=2`, 256 threads) FMA GEMV
   for M=1 (N>=16, N%8==0) hitting 600-734 GB/s (78-95% of S4000 GDDR6 peak)
   and rescuing narrow projections like N=24 (`in_proj_a/b`) from 1-CTA muBLAS
   (133 us -> 23 us, 5.8x).
2. `gemm_narrow_n`: single-stage BM=2, BN=1, BK=512 (`num_warps=2`) FMA kernel
   for 2<=M<=16, 16<=N<=64, K>=1024; parallelizes across (M/2)*N CTAs so
   `in_proj_a/b` (16, 5120, 24) drops from 132 us to 27 us (4.9x) with zero
   scratch and zero second launch.
3. `gemm_skinny_wide`: single-stage BM=16, BN=64, BK=64 (`num_warps=2`,
   `en_wmma=True`) WMMA kernel for 2<=M<=16, N>=16384, K%64==0, beating muBLAS
   on `mlp_gateup` (372 us -> 322 us, 1.15x BF16 / 2.8x FP16) and `lm_head`.
4. `silu_and_mul_ptr2d`: flat pointer-indexed BLOCK=1024, `num_warps=1` kernel
   beating native slot-0 by 1.03x-6.68x across R=16..16384.
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _t1(dtype):
    return nt.Tensor(1, dtype=dtype)


def _s64():
    return nt.Tensor(0, dtype=nt.int64)


def _sf32():
    return nt.Tensor(0, dtype=nt.float32)


def gemv_1stage_layout(a, w, out, n_dim, k_dim, w_s0, alpha):
    return (
        a.tile((1,)),
        w.tile((1,)),
        out.tile((1,)),
        n_dim,
        k_dim,
        w_s0,
        alpha,
    )


def gemv_1stage_app(a, w, out, n_dim, k_dim, w_s0, alpha):
    pid = ntl.program_id(0)
    ns = pid * 4 + ntl.arange(0, 4)
    n_mask = ns < n_dim
    ks = ntl.arange(0, 512)
    num_k_tiles = (k_dim + 511) // 512

    acc = ntl.zeros((4, 512), dtype=ntl.float32)
    for t_idx in range(0, num_k_tiles):
        k_off = t_idx * 512 + ks
        k_mask = k_off < k_dim
        a_vec = ntl.load(a.source.data_ptr() + k_off, k_mask, 0.0).to(ntl.float32)
        w_tile = ntl.load(
            w.source.data_ptr() + ns[:, None] * w_s0 + k_off[None, :],
            n_mask[:, None] & k_mask[None, :],
            0.0,
        ).to(ntl.float32)
        acc = acc + w_tile * a_vec[None, :]

    res = (ntl.sum(acc, 1) * alpha).to(out.dtype)
    ntl.store(out.source.data_ptr() + ns, res, n_mask)


def gemm_narrow_n_layout(a, w, out, m_dim, n_dim, k_dim, a_s0, w_s0, o_s0, alpha):
    return (
        a.tile((1,)),
        w.tile((1,)),
        out.tile((1,)),
        m_dim,
        n_dim,
        k_dim,
        a_s0,
        w_s0,
        o_s0,
        alpha,
    )


def gemm_narrow_n_app(a, w, out, m_dim, n_dim, k_dim, a_s0, w_s0, o_s0, alpha):
    pid = ntl.program_id(0)
    n_i32 = n_dim.to(ntl.int32)
    pid_m = pid // n_i32
    pid_n = (pid % n_i32).to(ntl.int64)
    ms = pid_m.to(ntl.int64) * 2 + ntl.arange(0, 2)
    m_mask = ms < m_dim
    ks = ntl.arange(0, 512)
    num_k_tiles = (k_dim + 511) // 512

    acc = ntl.zeros((2, 512), dtype=ntl.float32)
    for t_idx in range(0, num_k_tiles):
        k_off = t_idx * 512 + ks
        k_mask = k_off < k_dim
        w_vec = ntl.load(w.source.data_ptr() + pid_n * w_s0 + k_off, k_mask, 0.0).to(
            ntl.float32
        )
        a_tile = ntl.load(
            a.source.data_ptr() + ms[:, None] * a_s0 + k_off[None, :],
            m_mask[:, None] & k_mask[None, :],
            0.0,
        ).to(ntl.float32)
        acc = acc + a_tile * w_vec[None, :]

    res = (ntl.sum(acc, 1) * alpha).to(out.dtype)
    ntl.store(out.source.data_ptr() + ms * o_s0 + pid_n, res, m_mask)


def gemm_skinny_wide_layout(a, w, out, m_dim, n_dim, k_dim, a_s0, w_s0, o_s0, alpha):
    return (
        a.tile((1,)),
        w.tile((1,)),
        out.tile((1,)),
        m_dim,
        n_dim,
        k_dim,
        a_s0,
        w_s0,
        o_s0,
        alpha,
    )


def gemm_skinny_wide_app(a, w, out, m_dim, n_dim, k_dim, a_s0, w_s0, o_s0, alpha):
    pid = ntl.program_id(0)
    ms = ntl.arange(0, 16)
    m_mask = ms < m_dim
    ns = pid.to(ntl.int64) * 64 + ntl.arange(0, 64)
    n_mask = ns < n_dim
    ks = ntl.arange(0, 64)
    num_k_tiles = k_dim // 64

    acc = ntl.zeros((16, 64), dtype=ntl.float32)
    a_base = a.source.data_ptr() + ms[:, None] * a_s0 + ks[None, :]
    w_base = w.source.data_ptr() + ns[:, None] * w_s0 + ks[None, :]
    for t_idx in range(0, num_k_tiles):
        k_step = t_idx * 64
        a_tile = ntl.load(a_base + k_step, m_mask[:, None], 0.0)
        w_tile = ntl.load(w_base + k_step, n_mask[:, None], 0.0)
        acc = acc + ntl.dot(a_tile, ntl.transpose(w_tile))

    res = (acc * alpha).to(out.dtype)
    ntl.store(
        out.source.data_ptr() + ms[:, None] * o_s0 + ns[None, :],
        res,
        m_mask[:, None] & n_mask[None, :],
    )


def silu_and_mul_ptr2d_layout(inp, out, rows, hidden):
    return (
        inp.tile((1,)),
        out.tile((1,)),
        rows,
        hidden,
    )


def silu_and_mul_ptr2d_app(inp, out, rows, hidden):
    pid = ntl.program_id(0)
    cols_per_row = (hidden + 1023) // 1024
    row = pid // cols_per_row
    col_blk = pid % cols_per_row
    offs = col_blk * 1024 + ntl.arange(0, 1024)
    mask = (row < rows) & (offs < hidden)
    row_in = row * (2 * hidden)

    g = ntl.load(inp.source.data_ptr() + row_in + offs, mask, 0.0).to(ntl.float32)
    u = ntl.load(inp.source.data_ptr() + row_in + hidden + offs, mask, 0.0).to(
        ntl.float32
    )
    val = ((g / (1.0 + ntl.exp(-g))) * u).to(out.dtype)
    ntl.store(out.source.data_ptr() + row * hidden + offs, val, mask)


def replace_moore_fast_specs(
    specs: list[KernelSpec], prefix: str, dtypes
) -> list[KernelSpec]:
    """Replace generic `gemm` and `silu_and_mul` specs with S4000-tuned kernels."""
    gemm_prefixes = (
        f"{prefix}_gemv_splitk_",
        f"{prefix}_skinny_gemm_splitk_",
        f"{prefix}_gemm_reduce_",
    )
    silu_prefix = f"{prefix}_silu_and_mul_"

    replaced = []
    emitted_gemv = False
    emitted_silu = False

    for spec in specs:
        if spec.name.startswith(gemm_prefixes):
            if not emitted_gemv:
                emitted_gemv = True
                for td, suffix in dtypes:
                    replaced.extend(
                        (
                            KernelSpec(
                                name=f"{prefix}_gemv_1stage_{suffix}",
                                layout=gemv_1stage_layout,
                                application=gemv_1stage_app,
                                tensors=(
                                    _t1(td),
                                    _t1(td),
                                    _t1(td),
                                    _s64(),
                                    _s64(),
                                    _s64(),
                                    _sf32(),
                                ),
                                num_warps=2,
                                num_stages=1,
                                aligned_inputs=(0, 1, 2),
                                divisible_by={4: 16, 5: 16},
                            ),
                            KernelSpec(
                                name=f"{prefix}_gemm_narrow_n_{suffix}",
                                layout=gemm_narrow_n_layout,
                                application=gemm_narrow_n_app,
                                tensors=(
                                    _t1(td),
                                    _t1(td),
                                    _t1(td),
                                    _s64(),
                                    _s64(),
                                    _s64(),
                                    _s64(),
                                    _s64(),
                                    _s64(),
                                    _sf32(),
                                ),
                                num_warps=2,
                                num_stages=1,
                                aligned_inputs=(0, 1, 2),
                                divisible_by={5: 16, 6: 16, 7: 16},
                            ),
                            KernelSpec(
                                name=f"{prefix}_gemm_skinny_wide_{suffix}",
                                layout=gemm_skinny_wide_layout,
                                application=gemm_skinny_wide_app,
                                tensors=(
                                    _t1(td),
                                    _t1(td),
                                    _t1(td),
                                    _s64(),
                                    _s64(),
                                    _s64(),
                                    _s64(),
                                    _s64(),
                                    _s64(),
                                    _sf32(),
                                ),
                                num_warps=2,
                                num_stages=1,
                                aligned_inputs=(0, 1, 2),
                                divisible_by={4: 16, 5: 16, 6: 16, 7: 16, 8: 16},
                            ),
                        )
                    )
            continue

        if spec.name.startswith(silu_prefix):
            if not emitted_silu:
                emitted_silu = True
                for td, suffix in dtypes:
                    replaced.append(
                        KernelSpec(
                            name=f"{prefix}_silu_and_mul_ptr2d_{suffix}",
                            layout=silu_and_mul_ptr2d_layout,
                            application=silu_and_mul_ptr2d_app,
                            tensors=(_t1(td), _t1(td), _s64(), _s64()),
                            num_warps=1,
                            num_stages=1,
                            aligned_inputs=(0, 1),
                            divisible_by={3: 16},
                        )
                    )
            continue

        replaced.append(spec)

    return replaced
