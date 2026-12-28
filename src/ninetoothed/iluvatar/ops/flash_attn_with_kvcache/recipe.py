"""Contiguous BI-V150 decode. Mask both probability columns and value rows."""

from dataclasses import replace

import ninetoothed.language as ntl


def _split(q, k, v, tab, lens, pitch, q_pitch, part, lse, heads, splits):
    pid = ntl.program_id(0)
    batch = pid // (heads * splits)
    head = (pid // splits) % heads
    rows = ntl.arange(0, 16)
    cols = ntl.arange(0, 32)
    dims = ntl.arange(0, 128)
    length = ntl.maximum(0, ntl.load(lens.source.data_ptr() + batch).to(ntl.int64))
    query = ntl.load(
        q.source.data_ptr()
        + batch * q_pitch
        + (head * 7 + ntl.minimum(rows, 6))[:, None] * 128
        + dims[None, :]
    )
    peak = ntl.full((16,), -1e20, dtype=ntl.float32)
    den = ntl.zeros((16,), dtype=ntl.float32)
    acc = ntl.zeros((16, 128), dtype=ntl.float32)
    max_page_idx = ntl.maximum(0, pitch - 1)
    max_len = pitch * 256
    tiles = (length + 31) // 32
    chunk = (tiles + splits - 1) // splits
    start = (pid % splits) * chunk
    for tile in range(start, ntl.minimum(start + chunk, tiles)):
        pos = tile * 32
        page_idx = ntl.minimum(pos // 256, max_page_idx)
        page_id = ntl.maximum(
            0,
            ntl.load(tab.source.data_ptr() + batch * pitch + page_idx).to(ntl.int64),
        )
        tokens = page_id * 256 + (pos % 256) + cols
        offsets = (tokens * heads + head) * 128
        kt = ntl.load(k.source.data_ptr() + offsets[None, :] + dims[:, None])
        values = ntl.load(v.source.data_ptr() + offsets[:, None] + dims[None, :])
        token_pos = pos + cols
        row_valid = (token_pos < length) & (token_pos < max_len)
        values = ntl.where(row_valid[:, None], values, 0.0).to(q.dtype)
        scores = ntl.where(
            row_valid[None, :], ntl.dot(query, kt) * 0.08838834764831845, -1e20
        )
        maximum = ntl.maximum(peak, ntl.max(scores, 1))
        prob = ntl.where(
            row_valid[None, :],
            ntl.exp2((scores - maximum[:, None]) * 1.44269504089),
            0.0,
        )
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        acc = acc * alpha[:, None] + ntl.dot(prob.to(q.dtype), values)
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum
    safe_den = ntl.maximum(den, 1e-20)
    part = ntl.where(den[:, None] > 0.0, acc / safe_den[:, None], 0.0).to(part.dtype)
    stats = ntl.where(den > 0.0, peak + ntl.log2(safe_den) * 0.6931471805599453, -1e20)
    lse = (stats[:, None] + ntl.zeros((16, 128), dtype=ntl.float32)).to(lse.dtype)


def _kv2_s4(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split(q, k, v, tab, lens, pitch, q_pitch, part, lse, 2, 4)


def _kv2_s16(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split(q, k, v, tab, lens, pitch, q_pitch, part, lse, 2, 16)


def _kv4_s4(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split(q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 4)


def _kv4_s16(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split(q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 16)


def guarded_decode(spec, prefix):
    apps = {
        "kv2_s4": _kv2_s4,
        "kv2_s16": _kv2_s16,
        "kv4_s4": _kv4_s4,
        "kv4_s16": _kv4_s16,
    }
    for key, app in apps.items():
        if spec.name.startswith(f"{prefix}_decode_split_{key}_"):
            return replace(spec, application=app)
    return spec
