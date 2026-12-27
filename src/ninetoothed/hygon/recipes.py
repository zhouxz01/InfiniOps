"""Hygon BW1000 (gfx936, wave64) specialized NineToothed ST3 Decode recipes.

Replaces shared specs via `triton_builder.build_platform(..., spec_transform=...)`
without modifying shared `src/ninetoothed/ops/`:
  1. Single-stage 128-bit FMA GEMV (`gemv_1stage`: BN=4, BK=512, nw=4, ns=1)
     for M=1 medium/wide projections (`2048 <= N <= 17408`, `K % 512 == 0`),
     replacing all two-stage Split-K GEMM + reduce kernels (zero ScratchPool).
  2. Single-stage narrow-N GEMV (`gemv_narrow`: BN=1, BK=1024, nw=8, ns=1)
     for M=1 narrow projections (`1 <= N <= 64`, `K % 1024 == 0`, e.g. GDN
     `in_proj_a/b` `N=24`, eliminating slow rocBLAS GSU4+PostGSU dispatch).
  3. Split-D128 coalesced `decode_split_hd256_s{4,8,16}` (BN=32, nw=2, ns=1)
     with NaN-safe V tail masking and `num_blocks`-guarded page lookup.
  4. Low-register `recurrent_gdr` (DV=16, nw=1, ns=1; 8 blocks/head) with
     `pool_size`-guarded slot bounds matching native invalid-slot zeroing.
  5. Filter unused `vision_dense_hd128_{bf16,fp16}` (kEnableVisionHd72=false).
"""

from dataclasses import replace

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _t1(dtype):
    return nt.Tensor(1, dtype=dtype)


def _s64():
    return nt.Tensor(0, dtype=nt.int64)


def _sf32():
    return nt.Tensor(0, dtype=nt.float32)


def gemv_1stage_layout(a, w, out, n_dim, k_tiles, w_s0_tiles, alpha):
    return (
        a.tile((1,)),
        w.tile((1,)),
        out.tile((1,)),
        n_dim,
        k_tiles,
        w_s0_tiles,
        alpha,
    )


def gemv_1stage_app(a, w, out, n_dim, k_tiles, w_s0_tiles, alpha):
    pid = ntl.program_id(0)
    ns = pid * 4 + ntl.arange(0, 4)
    n_mask = ns < n_dim
    safe_ns = ntl.minimum(ns, n_dim - 1)
    ks = ntl.arange(0, 512)
    w_stride = w_s0_tiles * 512

    acc = ntl.zeros((4, 512), dtype=ntl.float32)
    for t_idx in range(0, k_tiles):
        k_off = t_idx * 512 + ks
        a_vec = ntl.load(a.source.data_ptr() + k_off).to(ntl.float32)
        w_tile = ntl.load(
            w.source.data_ptr() + safe_ns[:, None] * w_stride + k_off[None, :]
        ).to(ntl.float32)
        acc = acc + w_tile * a_vec[None, :]

    res = (ntl.sum(acc, 1) * alpha).to(out.dtype)
    ntl.store(out.source.data_ptr() + ns, res, n_mask)


def gemv_narrow_layout(a, w, out, n_dim, k_tiles, w_s0_tiles, alpha):
    return (
        a.tile((1,)),
        w.tile((1,)),
        out.tile((1,)),
        n_dim,
        k_tiles,
        w_s0_tiles,
        alpha,
    )


def gemv_narrow_app(a, w, out, n_dim, k_tiles, w_s0_tiles, alpha):
    pid = ntl.program_id(0)
    n_valid = pid < n_dim
    safe_n = ntl.minimum(pid, n_dim - 1)
    ks = ntl.arange(0, 1024)
    w_stride = w_s0_tiles * 1024

    acc = ntl.zeros((1024,), dtype=ntl.float32)
    for t_idx in range(0, k_tiles):
        k_off = t_idx * 1024 + ks
        a_vec = ntl.load(a.source.data_ptr() + k_off).to(ntl.float32)
        w_vec = ntl.load(w.source.data_ptr() + safe_n * w_stride + k_off).to(
            ntl.float32
        )
        acc = acc + w_vec * a_vec

    val = (ntl.sum(acc, 0) * alpha).to(out.dtype)
    ntl.store(out.source.data_ptr() + pid, val, n_valid)


def decode_split_hd256_d128_layout(
    query,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    partial_out,
    lse_out,
    table_pitch,
    num_heads,
    num_kv_heads,
    q_s0,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    scale,
    num_blocks,
):
    return (
        query.tile((1,)),
        k_cache.tile((1,)),
        v_cache.tile((1,)),
        block_table.tile((1,)),
        cache_seqlens.tile((1,)),
        partial_out.tile((1,)),
        lse_out.tile((1,)),
        table_pitch,
        num_heads,
        num_kv_heads,
        q_s0,
        q_s2,
        k_s0,
        k_s1,
        k_s2,
        v_s0,
        v_s1,
        v_s2,
        scale,
        num_blocks,
    )


def _decode_split_hd256_d128_body(
    query,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    partial_out,
    lse_out,
    table_pitch,
    num_heads,
    num_kv_heads,
    q_s0,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    scale,
    num_blocks,
    num_splits,
    num_splits_minus_1,
):
    pid = ntl.program_id(0)
    split = pid % num_splits
    kv_head = (pid // num_splits) % num_kv_heads
    batch_idx = pid // (num_kv_heads * num_splits)
    group_ratio = num_heads // num_kv_heads

    rows = ntl.arange(0, 16)
    row_mask = rows < group_ratio
    safe_rows = ntl.minimum(rows, group_ratio - 1)
    d128 = ntl.arange(0, 128)
    cols = ntl.arange(0, 32)

    raw_len = ntl.load(cache_seqlens.source.data_ptr() + batch_idx).to(ntl.int64)
    length = ntl.minimum(ntl.maximum(raw_len, 0), table_pitch * 256)
    q_head_idx = kv_head * group_ratio + safe_rows
    q_base = query.source.data_ptr() + batch_idx * q_s0 + q_head_idx[:, None] * q_s2
    q0 = ntl.load(q_base + d128[None, :], row_mask[:, None], 0.0)
    q1 = ntl.load(q_base + 128 + d128[None, :], row_mask[:, None], 0.0)

    peak = ntl.full((16,), -1e20, dtype=ntl.float32)
    den = ntl.zeros((16,), dtype=ntl.float32)
    acc0 = ntl.zeros((16, 128), dtype=ntl.float32)
    acc1 = ntl.zeros((16, 128), dtype=ntl.float32)

    total_tiles = (length + 31) // 32
    steps = ntl.maximum(0, (total_tiles + num_splits_minus_1 - split) // num_splits)
    for step in range(0, steps):
        tile_idx = split + step * num_splits
        pos = tile_idx * 32
        page_idx = ntl.minimum(pos // 256, table_pitch - 1)
        page_id = ntl.load(
            block_table.source.data_ptr() + batch_idx * table_pitch + page_idx
        ).to(ntl.int64)
        page_valid = (page_id >= 0) & (page_id < num_blocks)
        safe_page_id = ntl.where(page_valid, page_id, 0)
        in_page = pos % 256
        k_base = (
            k_cache.source.data_ptr()
            + safe_page_id * k_s0
            + (in_page + cols[:, None]) * k_s1
            + kv_head * k_s2
        )
        v_base = (
            v_cache.source.data_ptr()
            + safe_page_id * v_s0
            + (in_page + cols[:, None]) * v_s1
            + kv_head * v_s2
        )
        kv_mask = page_valid & ((pos + cols[:, None]) < length)

        k0 = ntl.load(k_base + d128[None, :], kv_mask, 0.0)
        k1 = ntl.load(k_base + 128 + d128[None, :], kv_mask, 0.0)
        score = (
            ntl.dot(q0, ntl.transpose(k0)) + ntl.dot(q1, ntl.transpose(k1))
        ) * scale

        valid = page_valid & ((pos + cols[None, :]) < length)
        score = ntl.where(valid, score, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.where(
            valid,
            ntl.exp2((score - maximum[:, None]) * 1.44269504089),
            0.0,
        )
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        p_cast = prob.to(query.dtype)

        v0 = ntl.load(v_base + d128[None, :], kv_mask, 0.0).to(query.dtype)
        v1 = ntl.load(v_base + 128 + d128[None, :], kv_mask, 0.0).to(query.dtype)
        acc0 = acc0 * alpha[:, None] + ntl.dot(p_cast, v0)
        acc1 = acc1 * alpha[:, None] + ntl.dot(p_cast, v1)
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum

    safe_den = ntl.maximum(den, 1e-20)
    inv_den = ntl.where(den > 0.0, 1.0 / safe_den, 0.0)
    lse_vec = ntl.where(
        den > 0.0,
        peak + ntl.log2(safe_den) * 0.6931471805599453,
        -1e20,
    )
    partial_row = pid * group_ratio + rows
    ntl.store(
        partial_out.source.data_ptr() + partial_row[:, None] * 256 + d128[None, :],
        acc0 * inv_den[:, None],
        row_mask[:, None],
    )
    ntl.store(
        partial_out.source.data_ptr()
        + partial_row[:, None] * 256
        + 128
        + d128[None, :],
        acc1 * inv_den[:, None],
        row_mask[:, None],
    )
    ntl.store(lse_out.source.data_ptr() + partial_row, lse_vec, row_mask)


def decode_split_hd256_s4_d128(
    query,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    partial_out,
    lse_out,
    table_pitch,
    num_heads,
    num_kv_heads,
    q_s0,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    scale,
    num_blocks,
):
    _decode_split_hd256_d128_body(
        query,
        k_cache,
        v_cache,
        block_table,
        cache_seqlens,
        partial_out,
        lse_out,
        table_pitch,
        num_heads,
        num_kv_heads,
        q_s0,
        q_s2,
        k_s0,
        k_s1,
        k_s2,
        v_s0,
        v_s1,
        v_s2,
        scale,
        num_blocks,
        4,
        3,
    )


def decode_split_hd256_s8_d128(
    query,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    partial_out,
    lse_out,
    table_pitch,
    num_heads,
    num_kv_heads,
    q_s0,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    scale,
    num_blocks,
):
    _decode_split_hd256_d128_body(
        query,
        k_cache,
        v_cache,
        block_table,
        cache_seqlens,
        partial_out,
        lse_out,
        table_pitch,
        num_heads,
        num_kv_heads,
        q_s0,
        q_s2,
        k_s0,
        k_s1,
        k_s2,
        v_s0,
        v_s1,
        v_s2,
        scale,
        num_blocks,
        8,
        7,
    )


def decode_split_hd256_s16_d128(
    query,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    partial_out,
    lse_out,
    table_pitch,
    num_heads,
    num_kv_heads,
    q_s0,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    scale,
    num_blocks,
):
    _decode_split_hd256_d128_body(
        query,
        k_cache,
        v_cache,
        block_table,
        cache_seqlens,
        partial_out,
        lse_out,
        table_pitch,
        num_heads,
        num_kv_heads,
        q_s0,
        q_s2,
        k_s0,
        k_s1,
        k_s2,
        v_s0,
        v_s1,
        v_s2,
        scale,
        num_blocks,
        16,
        15,
    )


def recurrent_gdr_dv16_layout(
    q,
    k,
    v,
    g,
    beta,
    state,
    init_idx,
    final_idx,
    out,
    hv,
    group_ratio,
    q_s0,
    q_s2,
    k_s0,
    k_s2,
    v_s0,
    v_s2,
    g_s0,
    g_s2,
    b_s0,
    b_s2,
    o_s0,
    o_s2,
    use_l2norm,
    pool_size,
):
    return (
        q.tile((1,)),
        k.tile((1,)),
        v.tile((1,)),
        g.tile((1,)),
        beta.tile((1,)),
        state.tile((1,)),
        init_idx.tile((1,)),
        final_idx.tile((1,)),
        out.tile((1,)),
        hv,
        group_ratio,
        q_s0,
        q_s2,
        k_s0,
        k_s2,
        v_s0,
        v_s2,
        g_s0,
        g_s2,
        b_s0,
        b_s2,
        o_s0,
        o_s2,
        use_l2norm,
        pool_size,
    )


def recurrent_gdr_dv16_app(
    q,
    k,
    v,
    g,
    beta,
    state,
    init_idx,
    final_idx,
    out,
    hv,
    group_ratio,
    q_s0,
    q_s2,
    k_s0,
    k_s2,
    v_s0,
    v_s2,
    g_s0,
    g_s2,
    b_s0,
    b_s2,
    o_s0,
    o_s2,
    use_l2norm,
    pool_size,
):
    pid = ntl.program_id(0)
    dv_blk = pid % 8
    tmp = pid // 8
    head_v = tmp % hv
    req = tmp // hv
    head_k = head_v // group_ratio

    dk = ntl.arange(0, 128)
    dv = dv_blk * 16 + ntl.arange(0, 16)

    rslot = ntl.load(init_idx.source.data_ptr() + req).to(ntl.int64)
    wslot = ntl.load(final_idx.source.data_ptr() + req).to(ntl.int64)
    slot_valid = (rslot >= 0) & (rslot < pool_size) & (wslot >= 0) & (wslot < pool_size)
    if slot_valid:
        q_vec = ntl.load(q.source.data_ptr() + req * q_s0 + head_k * q_s2 + dk).to(
            ntl.float32
        )
        k_vec = ntl.load(k.source.data_ptr() + req * k_s0 + head_k * k_s2 + dk).to(
            ntl.float32
        )
        if use_l2norm != 0:
            q_vec = q_vec * ntl.rsqrt(ntl.sum(q_vec * q_vec, 0) + 1e-6)
            k_vec = k_vec * ntl.rsqrt(ntl.sum(k_vec * k_vec, 0) + 1e-6)
        q_vec = q_vec * 0.08838834764831845

        v_tile = ntl.load(v.source.data_ptr() + req * v_s0 + head_v * v_s2 + dv).to(
            ntl.float32
        )
        g_val = ntl.load(g.source.data_ptr() + req * g_s0 + head_v * g_s2).to(
            ntl.float32
        )
        beta_val = ntl.load(beta.source.data_ptr() + req * b_s0 + head_v * b_s2).to(
            ntl.float32
        )

        r_base = ((rslot * hv + head_v) * 128 + dv[:, None]) * 128 + dk[None, :]
        s_tile = ntl.load(state.source.data_ptr() + r_base).to(ntl.float32)

        s_tile = s_tile * ntl.exp(g_val)
        sk = ntl.sum(s_tile * k_vec[None, :], 1)
        v_new = beta_val * (v_tile - sk)
        s_tile = s_tile + v_new[:, None] * k_vec[None, :]

        w_base = ((wslot * hv + head_v) * 128 + dv[:, None]) * 128 + dk[None, :]
        ntl.store(state.source.data_ptr() + w_base, s_tile.to(state.dtype))

        o_tile = ntl.sum(s_tile * q_vec[None, :], 1)
        ntl.store(
            out.source.data_ptr() + req * o_s0 + head_v * o_s2 + dv,
            o_tile.to(out.dtype),
        )
    else:
        ntl.store(
            out.source.data_ptr() + req * o_s0 + head_v * o_s2 + dv,
            ntl.zeros((16,), dtype=ntl.float32).to(out.dtype),
        )


_DECODE_SPLIT_APPS = {
    4: decode_split_hd256_s4_d128,
    8: decode_split_hd256_s8_d128,
    16: decode_split_hd256_s16_d128,
}


def transform_hygon_specs(
    specs: list[KernelSpec], prefix: str, dtypes
) -> list[KernelSpec]:
    """Replace shared GEMM, FA decode split, and RecurrentGDR with BW1000 specs."""
    gemm_prefixes = (
        f"{prefix}_gemv_splitk_",
        f"{prefix}_skinny_gemm_splitk_",
        f"{prefix}_gemm_reduce_",
    )
    out = []
    emitted_gemv = False

    for spec in specs:
        if spec.name.startswith(gemm_prefixes):
            if not emitted_gemv:
                emitted_gemv = True
                for td, suffix in dtypes:
                    out.extend(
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
                                num_warps=4,
                                num_stages=1,
                                aligned_inputs=(0, 1, 2),
                                divisible_by={3: 16},
                            ),
                            KernelSpec(
                                name=f"{prefix}_gemv_narrow_{suffix}",
                                layout=gemv_narrow_layout,
                                application=gemv_narrow_app,
                                tensors=(
                                    _t1(td),
                                    _t1(td),
                                    _t1(td),
                                    _s64(),
                                    _s64(),
                                    _s64(),
                                    _sf32(),
                                ),
                                num_warps=8,
                                num_stages=1,
                                aligned_inputs=(0, 1, 2),
                            ),
                        )
                    )
            continue

        if spec.name.startswith(f"{prefix}_vision_dense_hd128_"):
            continue

        if spec.name.startswith(f"{prefix}_recurrent_gdr_"):
            out.append(
                replace(
                    spec,
                    layout=recurrent_gdr_dv16_layout,
                    application=recurrent_gdr_dv16_app,
                    tensors=(*spec.tensors, _s64()),
                    num_warps=1,
                    num_stages=1,
                )
            )
            continue

        replaced_fa = False
        for splits, app in _DECODE_SPLIT_APPS.items():
            if spec.name.startswith(f"{prefix}_decode_split_hd256_s{splits}_"):
                out.append(
                    replace(
                        spec,
                        layout=decode_split_hd256_d128_layout,
                        application=app,
                        tensors=(*spec.tensors, _s64()),
                        num_warps=2,
                        num_stages=1,
                    )
                )
                replaced_fa = True
                break
        if replaced_fa:
            continue

        out.append(spec)

    return out
