"""BI-V150 64x64 prefill with request-local traversal and NaN-safe value tails."""

from dataclasses import replace

import ninetoothed.language as ntl


def _paged_prefill_body(
    query,
    k_cache,
    v_cache,
    cu_seqlens_q,
    cu_seqlens_k,
    block_table,
    batch_size,
    table_pitch,
    total_tokens,
    max_tiles,
    query_pitch,
    out,
    kv_heads,
    kv_tok_stride,
):
    pid = ntl.program_id(0)
    num_q_chunks = (total_tokens + 63) // 64
    q_start = (pid % num_q_chunks) * 64
    head_idx = pid // num_q_chunks
    q_end_row = ntl.minimum(q_start + 63, total_tokens - 1)

    first_req = 0
    last_req = 0
    for req_idx in range(1, batch_size):
        boundary = ntl.load(cu_seqlens_q.source.data_ptr() + req_idx)
        first_req = first_req + (q_start >= boundary).to(ntl.int32)
        last_req = last_req + (q_end_row >= boundary).to(ntl.int32)

    head_dims = ntl.arange(0, 128)
    q_rows = q_start + ntl.arange(0, 64)
    kv_cols = ntl.arange(0, 64)
    safe_q_rows = ntl.minimum(q_rows, total_tokens - 1)
    q_block = ntl.load(
        query.source.data_ptr()
        + (safe_q_rows * query_pitch + head_idx * 128)[:, None]
        + head_dims[None, :]
    )

    running_max = ntl.full((64,), -1e20, dtype=ntl.float32)
    running_sum = ntl.zeros((64,), dtype=ntl.float32)
    acc = ntl.zeros((64, 128), dtype=ntl.float32)

    max_table_page = ntl.maximum(0, table_pitch - 1)
    max_table_tiles = ntl.minimum(max_tiles, ntl.maximum(0, table_pitch) * 4)

    # Visit only live tiles. Empty requests between two rows have no valid page.
    for req_idx in range(first_req, last_req + 1):
        req_q_start = ntl.load(cu_seqlens_q.source.data_ptr() + req_idx)
        req_q_end = ntl.load(cu_seqlens_q.source.data_ptr() + req_idx + 1)
        req_k_len = ntl.maximum(
            0,
            ntl.load(cu_seqlens_k.source.data_ptr() + req_idx + 1).to(ntl.int64)
            - ntl.load(cu_seqlens_k.source.data_ptr() + req_idx),
        )
        max_page = ntl.minimum(
            ntl.maximum(0, (req_k_len - 1) // 256),
            max_table_page,
        )
        limit = ntl.minimum(
            req_k_len, ntl.maximum(0, req_k_len + q_end_row - req_q_end + 1)
        )
        tiles = ntl.where(req_q_start < req_q_end, (limit + 63) // 64, 0)
        # Use distinct SSA loop carriers for the request and tile loops.
        local_acc = acc
        local_running_max = running_max
        local_running_sum = running_sum
        for tile in range(0, ntl.minimum(tiles, max_table_tiles)):
            kv_pos = tile * 64
            page_id = ntl.maximum(
                0,
                ntl.load(
                    block_table.source.data_ptr()
                    + req_idx * table_pitch
                    + ntl.minimum(kv_pos // 256, max_page)
                ).to(ntl.int64),
            )
            kv_base = ((page_id * 256 + kv_pos % 256) * kv_heads + head_idx // 7) * 128

            k_tile_t = ntl.load(
                k_cache.source.data_ptr()
                + kv_base
                + head_dims[:, None]
                + kv_cols[None, :] * kv_tok_stride
            )
            v_tile = ntl.load(
                v_cache.source.data_ptr()
                + kv_base
                + kv_cols[:, None] * kv_tok_stride
                + head_dims[None, :]
            )

            valid = (
                (q_rows[:, None] >= req_q_start)
                & (q_rows[:, None] < req_q_end)
                & (kv_pos + kv_cols[None, :] < req_k_len)
                & (kv_pos + kv_cols[None, :] <= req_k_len + q_rows[:, None] - req_q_end)
            )
            scores = ntl.where(
                valid,
                ntl.dot(q_block, k_tile_t) * 0.08838834764831845,
                -1e20,
            )

            new_max = ntl.maximum(local_running_max, ntl.max(scores, 1))
            probs = ntl.where(
                valid,
                ntl.exp2((scores - new_max[:, None]) * 1.44269504089),
                0.0,
            )
            rescale = ntl.exp2((local_running_max - new_max) * 1.44269504089)
            v_tile = ntl.where(kv_pos + kv_cols[:, None] < req_k_len, v_tile, 0.0).to(
                query.dtype
            )
            local_acc = local_acc * rescale[:, None] + ntl.dot(
                probs.to(query.dtype), v_tile
            )
            local_running_sum = local_running_sum * rescale + ntl.sum(probs, 1)
            local_running_max = new_max
        acc = local_acc
        running_max = local_running_max
        running_sum = local_running_sum

    out = (acc / ntl.maximum(running_sum, 1e-20)[:, None]).to(out.dtype)


def _prefill_kv2_64x64(
    query,
    k_cache,
    v_cache,
    cu_seqlens_q,
    cu_seqlens_k,
    block_table,
    batch_size,
    table_pitch,
    total_tokens,
    max_tiles,
    query_pitch,
    out,
):
    _paged_prefill_body(
        query,
        k_cache,
        v_cache,
        cu_seqlens_q,
        cu_seqlens_k,
        block_table,
        batch_size,
        table_pitch,
        total_tokens,
        max_tiles,
        query_pitch,
        out,
        2,
        256,
    )


def _prefill_kv4_64x64(
    query,
    k_cache,
    v_cache,
    cu_seqlens_q,
    cu_seqlens_k,
    block_table,
    batch_size,
    table_pitch,
    total_tokens,
    max_tiles,
    query_pitch,
    out,
):
    _paged_prefill_body(
        query,
        k_cache,
        v_cache,
        cu_seqlens_q,
        cu_seqlens_k,
        block_table,
        batch_size,
        table_pitch,
        total_tokens,
        max_tiles,
        query_pitch,
        out,
        4,
        512,
    )


def guarded_prefill(spec, prefix):
    for heads, app in ((2, _prefill_kv2_64x64), (4, _prefill_kv4_64x64)):
        if spec.name.startswith(f"{prefix}_prefill_kv{heads}_"):
            return replace(spec, application=app)
    return spec
