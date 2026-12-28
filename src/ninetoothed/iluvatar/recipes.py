"""Iluvatar BI-V150 specialized NineToothed recipes (ivcore11, 64-lane warps).

Replaces or augments shared specs via `triton_builder.build_platform(...,
spec_transform=...)` without modifying shared `src/ninetoothed/ops/`:
  1. Split-D128 coalesced `decode_split_hd256_s{4,8,16}` (BN=16, nw=2, ns=1).
  2. Split-D128 coalesced `prefill_hd256` (BM=32, BN=32, nw=2, ns=1).
  3. Low-register `recurrent_gdr` (DV=8, nw=1, ns=1; 16 blocks/head).
  4. Coalesced `chunk_gdr_state` (DV=64, nw=4, ns=1; coalesced state R/W).
  5. 3D-strided `rms_norm_256_3d` (nw=1, ns=1; covers q_norm/k_norm).
  6. Row-strided `gdn_gating` (nw=1, ns=1; covers B=16 strided [B, 1, H]).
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
    cols = ntl.arange(0, 16)

    length = ntl.load(cache_seqlens.source.data_ptr() + batch_idx).to(ntl.int64)
    length = ntl.maximum(0, ntl.minimum(length, table_pitch * 256))
    q_head_idx = kv_head * group_ratio + safe_rows
    q_base = query.source.data_ptr() + batch_idx * q_s0 + q_head_idx[:, None] * q_s2
    q0 = ntl.load(q_base + d128[None, :], row_mask[:, None], 0.0)
    q1 = ntl.load(q_base + 128 + d128[None, :], row_mask[:, None], 0.0)

    peak = ntl.full((16,), -1e20, dtype=ntl.float32)
    den = ntl.zeros((16,), dtype=ntl.float32)
    acc0 = ntl.zeros((16, 128), dtype=ntl.float32)
    acc1 = ntl.zeros((16, 128), dtype=ntl.float32)

    total_tiles = (length + 15) // 16
    steps = ntl.maximum(0, (total_tiles + num_splits_minus_1 - split) // num_splits)
    for step in range(0, steps):
        tile_idx = split + step * num_splits
        pos = tile_idx * 16
        page_idx = ntl.minimum(pos // 256, ntl.maximum(0, table_pitch - 1))
        raw_page_id = ntl.load(
            block_table.source.data_ptr() + batch_idx * table_pitch + page_idx
        ).to(ntl.int64)
        page_ok = raw_page_id >= 0
        page_id = ntl.maximum(0, raw_page_id)
        in_page = pos % 256
        k_base = (
            k_cache.source.data_ptr()
            + page_id * k_s0
            + (in_page + cols[:, None]) * k_s1
            + kv_head * k_s2
        )
        v_base = (
            v_cache.source.data_ptr()
            + page_id * v_s0
            + (in_page + cols[:, None]) * v_s1
            + kv_head * v_s2
        )

        k0 = ntl.load(k_base + d128[None, :])
        k1 = ntl.load(k_base + 128 + d128[None, :])
        score = (
            ntl.dot(q0, ntl.transpose(k0)) + ntl.dot(q1, ntl.transpose(k1))
        ) * scale

        valid = page_ok & ((pos + cols[None, :]) < length)
        score = ntl.where(valid, score, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.where(
            valid,
            ntl.exp2((score - maximum[:, None]) * 1.44269504089),
            0.0,
        )
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        p_cast = prob.to(query.dtype)
        v0 = ntl.load(v_base + d128[None, :])
        v1 = ntl.load(v_base + 128 + d128[None, :])
        valid_v = page_ok & ((pos + cols[:, None]) < length)
        v0 = ntl.where(valid_v, v0, 0.0).to(query.dtype)
        v1 = ntl.where(valid_v, v1, 0.0).to(query.dtype)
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
        16,
        15,
    )


def prefill_hd256_d128_app(
    query,
    k_cache,
    v_cache,
    cu_seqlens_q,
    cu_seqlens_k,
    block_table,
    out,
    batch_size,
    table_pitch,
    total_tokens,
    max_tiles,
    num_heads,
    num_kv_heads,
    q_s0,
    q_s1,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    o_s0,
    o_s1,
    scale,
):
    pid = ntl.program_id(0)
    num_q_chunks = (total_tokens + 31) // 32
    q_start = (pid % num_q_chunks) * 32
    head_idx = pid // num_q_chunks
    group_ratio = num_heads // num_kv_heads
    kv_head = head_idx // group_ratio
    q_end_row = ntl.minimum(q_start + 31, total_tokens - 1)

    first_req = 0
    last_req = 0
    for req_idx in range(1, batch_size):
        boundary = ntl.load(cu_seqlens_q.source.data_ptr() + req_idx)
        first_req = first_req + (q_start >= boundary).to(ntl.int32)
        last_req = last_req + (q_end_row >= boundary).to(ntl.int32)

    d128 = ntl.arange(0, 128)
    q_rows = q_start + ntl.arange(0, 32)
    q_mask = q_rows < total_tokens
    kv_cols = ntl.arange(0, 32)

    q_base = query.source.data_ptr() + q_rows[:, None] * q_s0 + head_idx * q_s1
    q0 = ntl.load(q_base + d128[None, :], q_mask[:, None], 0.0)
    q1 = ntl.load(q_base + 128 + d128[None, :], q_mask[:, None], 0.0)

    running_max = ntl.full((32,), -1e20, dtype=ntl.float32)
    running_sum = ntl.zeros((32,), dtype=ntl.float32)
    acc0 = ntl.zeros((32, 128), dtype=ntl.float32)
    acc1 = ntl.zeros((32, 128), dtype=ntl.float32)

    # Visit only live tiles. Empty requests between two rows have no valid page.
    for req_idx in range(first_req, last_req + 1):
        req_q_start = ntl.load(cu_seqlens_q.source.data_ptr() + req_idx)
        req_q_end = ntl.load(cu_seqlens_q.source.data_ptr() + req_idx + 1)
        raw_k_len = ntl.load(cu_seqlens_k.source.data_ptr() + req_idx + 1).to(
            ntl.int64
        ) - ntl.load(cu_seqlens_k.source.data_ptr() + req_idx).to(ntl.int64)
        req_k_len = ntl.maximum(0, ntl.minimum(raw_k_len, table_pitch * 256))
        max_page = ntl.minimum(
            ntl.maximum(0, (req_k_len - 1) // 256), ntl.maximum(0, table_pitch - 1)
        )
        limit = ntl.minimum(
            req_k_len, ntl.maximum(0, req_k_len + q_end_row - req_q_end + 1)
        )
        tiles = ntl.where(
            (req_q_start < req_q_end) & (req_k_len > 0), (limit + 31) // 32, 0
        )
        # Use distinct SSA loop carriers for the request and tile loops.
        local_acc0 = acc0
        local_acc1 = acc1
        local_running_max = running_max
        local_running_sum = running_sum
        for tile in range(0, ntl.minimum(tiles, max_tiles)):
            kv_pos = tile * 32
            page_idx = ntl.minimum(kv_pos // 256, max_page)
            raw_page_id = ntl.load(
                block_table.source.data_ptr() + req_idx * table_pitch + page_idx
            ).to(ntl.int64)
            page_ok = raw_page_id >= 0
            page_id = ntl.maximum(0, raw_page_id)
            in_page = kv_pos % 256

            k_base = (
                k_cache.source.data_ptr()
                + page_id * k_s0
                + (in_page + kv_cols[:, None]) * k_s1
                + kv_head * k_s2
            )
            v_base = (
                v_cache.source.data_ptr()
                + page_id * v_s0
                + (in_page + kv_cols[:, None]) * v_s1
                + kv_head * v_s2
            )

            k0 = ntl.load(k_base + d128[None, :])
            k1 = ntl.load(k_base + 128 + d128[None, :])
            scores = (
                ntl.dot(q0, ntl.transpose(k0)) + ntl.dot(q1, ntl.transpose(k1))
            ) * scale

            valid = (
                page_ok
                & (q_rows[:, None] >= req_q_start)
                & (q_rows[:, None] < req_q_end)
                & (kv_pos + kv_cols[None, :] < req_k_len)
                & (kv_pos + kv_cols[None, :] <= req_k_len + q_rows[:, None] - req_q_end)
            )
            scores = ntl.where(valid, scores, -1e20)

            new_max = ntl.maximum(local_running_max, ntl.max(scores, 1))
            probs = ntl.where(
                valid,
                ntl.exp2((scores - new_max[:, None]) * 1.44269504089),
                0.0,
            )
            rescale = ntl.exp2((local_running_max - new_max) * 1.44269504089)
            p_cast = probs.to(query.dtype)
            v0 = ntl.load(v_base + d128[None, :])
            v1 = ntl.load(v_base + 128 + d128[None, :])
            valid_v = page_ok & (kv_pos + kv_cols[:, None] < req_k_len)
            v0 = ntl.where(valid_v, v0, 0.0).to(query.dtype)
            v1 = ntl.where(valid_v, v1, 0.0).to(query.dtype)
            local_acc0 = local_acc0 * rescale[:, None] + ntl.dot(p_cast, v0)
            local_acc1 = local_acc1 * rescale[:, None] + ntl.dot(p_cast, v1)
            local_running_sum = local_running_sum * rescale + ntl.sum(probs, 1)
            local_running_max = new_max
        acc0 = local_acc0
        acc1 = local_acc1
        running_max = local_running_max
        running_sum = local_running_sum

    inv_sum = ntl.where(running_sum > 0.0, 1.0 / ntl.maximum(running_sum, 1e-20), 0.0)
    o_base = out.source.data_ptr() + q_rows[:, None] * o_s0 + head_idx * o_s1
    ntl.store(
        o_base + d128[None, :],
        (acc0 * inv_sum[:, None]).to(out.dtype),
        q_mask[:, None],
    )
    ntl.store(
        o_base + 128 + d128[None, :],
        (acc1 * inv_sum[:, None]).to(out.dtype),
        q_mask[:, None],
    )


def recurrent_gdr_dv8_layout(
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


def recurrent_gdr_dv8_app(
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
    dv_blk = pid % 16
    tmp = pid // 16
    head_v = tmp % hv
    req = tmp // hv
    head_k = head_v // group_ratio

    dk = ntl.arange(0, 128)
    dv_local = ntl.arange(0, 8)
    dv = dv_blk * 8 + dv_local

    rslot = ntl.load(init_idx.source.data_ptr() + req).to(ntl.int64)
    wslot = ntl.load(final_idx.source.data_ptr() + req).to(ntl.int64)
    slot_ok = (rslot >= 0) & (rslot < pool_size) & (wslot >= 0) & (wslot < pool_size)

    if slot_ok:
        q_vec = ntl.load(q.source.data_ptr() + (req * q_s0 + head_k * q_s2) + dk).to(
            ntl.float32
        )
        k_vec = ntl.load(k.source.data_ptr() + (req * k_s0 + head_k * k_s2) + dk).to(
            ntl.float32
        )
        if use_l2norm != 0:
            q_vec = q_vec * ntl.rsqrt(ntl.sum(q_vec * q_vec, 0) + 1e-6)
            k_vec = k_vec * ntl.rsqrt(ntl.sum(k_vec * k_vec, 0) + 1e-6)
        q_vec = q_vec * 0.08838834764831845

        v_tile = ntl.load(v.source.data_ptr() + (req * v_s0 + head_v * v_s2) + dv).to(
            ntl.float32
        )
        g_val = ntl.load(g.source.data_ptr() + req * g_s0 + head_v * g_s2).to(
            ntl.float32
        )
        beta_val = ntl.load(beta.source.data_ptr() + req * b_s0 + head_v * b_s2).to(
            ntl.float32
        )

        r_base = state.source.data_ptr() + (
            (rslot * hv + head_v) * 16384 + dv_blk * 1024
        )
        w_base = state.source.data_ptr() + (
            (wslot * hv + head_v) * 16384 + dv_blk * 1024
        )
        loc = dv_local[:, None] * 128 + dk[None, :]

        s_tile = ntl.load(r_base + loc).to(ntl.float32)
        s_tile = s_tile * ntl.exp(g_val)
        sk = ntl.sum(s_tile * k_vec[None, :], 1)
        v_new = beta_val * (v_tile - sk)
        s_tile = s_tile + v_new[:, None] * k_vec[None, :]
        ntl.store(w_base + loc, s_tile.to(state.dtype))

        o_tile = ntl.sum(s_tile * q_vec[None, :], 1)
        ntl.store(
            out.source.data_ptr() + (req * o_s0 + head_v * o_s2) + dv,
            o_tile.to(out.dtype),
        )
    else:
        ntl.store(
            out.source.data_ptr() + (req * o_s0 + head_v * o_s2) + dv,
            ntl.zeros((8,), dtype=ntl.float32).to(out.dtype),
        )


def rms_norm_256_3d_layout(
    src, weight, out, rows, width, d1, in_s0, in_s1, out_s0, out_s1, eps
):
    return (
        src.tile((1,)),
        weight.tile((1,)),
        out.tile((1,)),
        rows,
        width,
        d1,
        in_s0,
        in_s1,
        out_s0,
        out_s1,
        eps,
    )


def rms_norm_256_3d_app(
    src, weight, out, rows, width, d1, in_s0, in_s1, out_s0, out_s1, eps
):
    row = ntl.program_id(0)
    t = row // d1
    h = row % d1
    cols = ntl.arange(0, 256)
    mask = (row < rows) & (cols < width)
    x = ntl.load(src.source.data_ptr() + t * in_s0 + h * in_s1 + cols, mask, 0.0).to(
        ntl.float32
    )
    w = ntl.load(weight.source.data_ptr() + cols, mask, 0.0).to(ntl.float32)
    vals = ntl.where(mask, x, 0.0)
    inv = ntl.rsqrt(ntl.sum(vals * vals, 0) / width.to(ntl.float32) + eps)
    y = vals * inv * w
    ntl.store(
        out.source.data_ptr() + t * out_s0 + h * out_s1 + cols,
        y.to(out.dtype),
        mask,
    )


def gdn_gating_strided_layout(
    a_log,
    a_in,
    b_in,
    dt_bias,
    g_out,
    beta_out,
    total,
    hidden,
    a_s0,
    b_s0,
    g_s0,
    beta_s0,
    beta,
    threshold,
):
    return (
        a_log.tile((1,)),
        a_in.tile((1,)),
        b_in.tile((1,)),
        dt_bias.tile((1,)),
        g_out.tile((1,)),
        beta_out.tile((1,)),
        total,
        hidden,
        a_s0,
        b_s0,
        g_s0,
        beta_s0,
        beta,
        threshold,
    )


def gdn_gating_strided_app(
    a_log,
    a_in,
    b_in,
    dt_bias,
    g_out,
    beta_out,
    total,
    hidden,
    a_s0,
    b_s0,
    g_s0,
    beta_s0,
    beta,
    threshold,
):
    pid = ntl.program_id(0)
    idx = pid * 256 + ntl.arange(0, 256)
    mask = idx < total
    r = idx // hidden
    h = idx % hidden
    a_val = ntl.load(a_in.source.data_ptr() + r * a_s0 + h, mask, 0.0).to(ntl.float32)
    b_val = ntl.load(b_in.source.data_ptr() + r * b_s0 + h, mask, 0.0).to(ntl.float32)
    dt_val = ntl.load(dt_bias.source.data_ptr() + h, mask, 0.0).to(ntl.float32)
    al_val = ntl.load(a_log.source.data_ptr() + h, mask, 0.0).to(ntl.float32)
    x = a_val + dt_val
    bx = beta * x
    sp = ntl.where(
        bx <= threshold,
        ntl.log(1.0 + ntl.exp(ntl.minimum(bx, threshold))) / beta,
        x,
    )
    g_val = -ntl.exp(al_val) * sp
    beta_val = 1.0 / (1.0 + ntl.exp(-b_val))
    ntl.store(g_out.source.data_ptr() + r * g_s0 + h, g_val, mask)
    ntl.store(beta_out.source.data_ptr() + r * beta_s0 + h, beta_val, mask)


_DECODE_SPLIT_APPS = {
    4: decode_split_hd256_s4_d128,
    8: decode_split_hd256_s8_d128,
    16: decode_split_hd256_s16_d128,
}


def transform_iluvatar_specs(specs, prefix: str, dtypes) -> list[KernelSpec]:
    """Replace shared specs with BI-V150-tuned variants and add rms_norm_256_3d."""
    tf = nt.float32
    out = []
    for spec in specs:
        replaced = False
        for splits, app in _DECODE_SPLIT_APPS.items():
            for _, suffix in dtypes:
                if spec.name == f"{prefix}_decode_split_hd256_s{splits}_{suffix}":
                    out.append(
                        replace(spec, application=app, num_warps=2, num_stages=1)
                    )
                    replaced = True
                    break
            if replaced:
                break
        if replaced:
            continue

        for td, suffix in dtypes:
            if spec.name == f"{prefix}_prefill_hd256_{suffix}":
                out.append(
                    replace(
                        spec,
                        application=prefill_hd256_d128_app,
                        num_warps=2,
                        num_stages=1,
                    )
                )
                replaced = True
                break
            if spec.name == f"{prefix}_recurrent_gdr_{suffix}":
                out.append(
                    replace(
                        spec,
                        layout=recurrent_gdr_dv8_layout,
                        application=recurrent_gdr_dv8_app,
                        tensors=(*spec.tensors, _s64()),
                        num_warps=1,
                        num_stages=1,
                    )
                )
                replaced = True
                break
            if spec.name == f"{prefix}_gdn_gating_{suffix}":
                out.append(
                    KernelSpec(
                        name=spec.name,
                        layout=gdn_gating_strided_layout,
                        application=gdn_gating_strided_app,
                        tensors=(
                            _t1(td),
                            _t1(td),
                            _t1(td),
                            _t1(td),
                            _t1(tf),
                            _t1(tf),
                            *(_s64() for _ in range(6)),
                            _sf32(),
                            _sf32(),
                        ),
                        num_warps=1,
                        num_stages=1,
                        aligned_inputs=(0, 3, 4, 5),
                    )
                )
                replaced = True
                break

        if not replaced:
            out.append(spec)

    for td, suffix in dtypes:
        out.append(
            KernelSpec(
                name=f"{prefix}_rms_norm_256_3d_{suffix}",
                layout=rms_norm_256_3d_layout,
                application=rms_norm_256_3d_app,
                tensors=(
                    _t1(td),
                    _t1(td),
                    _t1(td),
                    *(_s64() for _ in range(7)),
                    _sf32(),
                ),
                num_warps=1,
                num_stages=1,
                aligned_inputs=(0, 1, 2),
                divisible_by={4: 16, 6: 16, 7: 16, 8: 16, 9: 16},
            )
        )

    return out
