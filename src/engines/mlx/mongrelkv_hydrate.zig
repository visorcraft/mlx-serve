//! MLX engine adapter for two-phase atomic MongrelKV page hydration (`MKKV` v1/v2,
//! `MHSP` v1/v2, `CHSP` v1/v2) into per-slot `KVCache` and `SSMCacheEntry` GPU tensors.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const mongrelkv = @import("../../sdk/mongrelkv/root.zig");
const transformer_mod = @import("transformer.zig");
const Slot = @import("slot.zig").Slot;
const log = @import("../../sdk/util/log.zig");

const Transformer = transformer_mod.Transformer;
const SSMCacheEntry = transformer_mod.SSMCacheEntry;

/// Convert a finite host FP32 slice to an evaluated MLX array of `target_dtype`.
fn hostF32ToMlxChecked(
    data: []const f32,
    shape: []const c_int,
    target_dtype: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    for (data) |v| {
        if (!std.math.isFinite(v)) return error.MongrelKvNonFinite;
        if (target_dtype == .float16 and @abs(v) > 65504.0) return error.MongrelKvNonFinite;
    }
    const f32_arr = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32);
    if (target_dtype == .float32) {
        errdefer _ = mlx.mlx_array_free(f32_arr);
        try mlx.check(mlx.mlx_array_eval(f32_arr));
        return f32_arr;
    }
    defer _ = mlx.mlx_array_free(f32_arr);
    var cast = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cast);
    try mlx.check(mlx.mlx_astype(&cast, f32_arr, target_dtype, s));
    try mlx.check(mlx.mlx_array_eval(cast));
    return cast;
}

/// Prefill `[0, pos_offset)` into `slot.cache` when `pos_offset > 0` for a global-only `MKKV` page
/// so SWA layers hold the exact unpolluted system prompt prefix before sparse global injection.
fn prefillPrefixBeforeHydration(xfm: *Transformer, slot: *Slot, prefix_ids: []const u32) !void {
    if (prefix_ids.len == 0) return;
    const chunk_cap: usize = 2048;
    const ids_i32 = try slot.allocator.alloc(i32, prefix_ids.len);
    defer slot.allocator.free(ids_i32);
    for (prefix_ids, 0..) |id, idx| ids_i32[idx] = @intCast(id);

    const prev_prefill = slot.ctx.prefill;
    const prev_no_logits = slot.ctx.no_logits;
    slot.ctx.prefill = true;
    slot.ctx.no_logits = true;
    defer {
        slot.ctx.prefill = prev_prefill;
        slot.ctx.no_logits = prev_no_logits;
    }

    var pos: usize = 0;
    while (pos < ids_i32.len) {
        const end = @min(pos + chunk_cap, ids_i32.len);
        const span = ids_i32[pos..end];
        const inp = mlx.mlx_array_new_data(span.ptr, &[_]c_int{ 1, @intCast(span.len) }, 2, .int32);
        defer _ = mlx.mlx_array_free(inp);
        const out = try xfm.forwardWith(&slot.ctx, inp);
        _ = mlx.mlx_array_free(out);
        try mlx.checkError();
        pos = end;
    }
}

const StagedGpuKv = struct {
    layer_id: u32,
    k: mlx.mlx_array = .{ .ctx = null },
    v: mlx.mlx_array = .{ .ctx = null },
};

const StagedGpuRec = struct {
    layer_id: u32,
    conv: mlx.mlx_array = .{ .ctx = null },
    state: mlx.mlx_array = .{ .ctx = null },
};

const StagedGpuQsa = struct {
    layer_id: u32,
    ring: mlx.mlx_array = .{ .ctx = null },
    pooled: mlx.mlx_array = .{ .ctx = null },
    pool_stride: c_int = 4,
    n_pool: c_int = 0,
};

/// Two-phase atomic GPU hydration on the inference thread.
/// Re-verifies scheduler-pinned SHA-256 + CRC32 (TOCTOU guard), stages ALL GPU tensors,
/// and only commits into `slot.cache` / `slot.ssm_entries` once every buffer is materialized.
pub fn hydrateSlot(
    xfm: *Transformer,
    slot: *Slot,
    staged: *const mongrelkv.StagedHydration,
    pinned_sha256: []const u8,
    pinned_crc32: u32,
) ![]const u32 {
    // Phase 1A: Worker-side TOCTOU re-verification before any GPU work.
    staged.verifyStagedIntegrity(pinned_sha256, pinned_crc32) catch return error.MongrelKvToctouMismatch;

    if (staged.pos_offset > 0) {
        if (staged.format != .mkkv) return error.MongrelKvUnsupportedPosOffset;
        if (slot.full_prompt.len <= staged.pos_offset) return error.MongrelKvPromptTooShort;
        if (slot.vision_embeddings != null) return error.MongrelKvUnsupportedPosOffset;
        try prefillPrefixBeforeHydration(xfm, slot, slot.full_prompt[0..staged.pos_offset]);
    }

    const s = xfm.s;
    const kv_dtype: mlx.mlx_dtype = xfm.config.actDtype();
    const ssm_dtype: mlx.mlx_dtype = if (staged.format == .mhsp) xfm.config.ssmStateDtype() else .float32;

    // Phase 1B: Validate slot cache/SSM dimensions and stage ALL GPU arrays before mutating live state.
    for (staged.kv_layers) |l| {
        if (l.layer_id >= slot.cache.entries.len) return error.MongrelKvGeometryMismatch;
        if (slot.cache.entries[l.layer_id].offset != staged.pos_offset) return error.MongrelKvGeometryMismatch;
    }
    if (staged.recurrent_layers.len > 0 or staged.qsa_indexers.len > 0 or staged.ple_conv_f32.len > 0 or staged.tok_hist.len > 0) {
        const ssm = slot.ssm_entries orelse return error.MongrelKvUnsupportedArchitecture;
        for (staged.recurrent_layers) |r| {
            if (r.layer_id >= ssm.len) return error.MongrelKvGeometryMismatch;
        }
        for (staged.qsa_indexers) |q| {
            if (q.layer_id >= ssm.len) return error.MongrelKvGeometryMismatch;
        }
        if ((staged.ple_conv_f32.len > 0 or staged.tok_hist.len > 0) and staged.ple_layer_id >= ssm.len) {
            return error.MongrelKvGeometryMismatch;
        }
    }

    const gpu_kv = try slot.allocator.alloc(StagedGpuKv, staged.kv_layers.len);
    defer {
        for (gpu_kv) |g| {
            if (g.k.ctx != null) _ = mlx.mlx_array_free(g.k);
            if (g.v.ctx != null) _ = mlx.mlx_array_free(g.v);
        }
        slot.allocator.free(gpu_kv);
    }
    for (gpu_kv) |*g| g.* = .{ .layer_id = 0 };

    const gpu_rec = try slot.allocator.alloc(StagedGpuRec, staged.recurrent_layers.len);
    defer {
        for (gpu_rec) |g| {
            if (g.conv.ctx != null) _ = mlx.mlx_array_free(g.conv);
            if (g.state.ctx != null) _ = mlx.mlx_array_free(g.state);
        }
        slot.allocator.free(gpu_rec);
    }
    for (gpu_rec) |*g| g.* = .{ .layer_id = 0 };

    const gpu_qsa = try slot.allocator.alloc(StagedGpuQsa, staged.qsa_indexers.len);
    defer {
        for (gpu_qsa) |g| {
            if (g.ring.ctx != null) _ = mlx.mlx_array_free(g.ring);
            if (g.pooled.ctx != null) _ = mlx.mlx_array_free(g.pooled);
        }
        slot.allocator.free(gpu_qsa);
    }
    for (gpu_qsa) |*g| g.* = .{ .layer_id = 0 };

    var gpu_ple: mlx.mlx_array = .{ .ctx = null };
    defer if (gpu_ple.ctx != null) {
        _ = mlx.mlx_array_free(gpu_ple);
    };

    for (staged.kv_layers, 0..) |l, i| {
        const sh = [_]c_int{ 1, @intCast(l.n_kv_heads), @intCast(l.n_tokens), @intCast(l.head_dim) };
        gpu_kv[i].layer_id = l.layer_id;
        gpu_kv[i].k = try hostF32ToMlxChecked(l.k_bhtd, &sh, kv_dtype, s);
        gpu_kv[i].v = try hostF32ToMlxChecked(l.v_bhtd, &sh, kv_dtype, s);
    }
    for (staged.recurrent_layers, 0..) |r, i| {
        gpu_rec[i].layer_id = r.layer_id;
        if (r.conv_f32.len > 0) {
            const csh = [_]c_int{ 1, @intCast(r.conv_rows), @intCast(r.conv_dim) };
            gpu_rec[i].conv = try hostF32ToMlxChecked(r.conv_f32, &csh, kv_dtype, s);
        }
        if (r.state_f32.len > 0) {
            const ssh = [_]c_int{ 1, @intCast(r.state_d0), @intCast(r.state_d1), @intCast(r.state_d2) };
            gpu_rec[i].state = try hostF32ToMlxChecked(r.state_f32, &ssh, ssm_dtype, s);
        }
    }
    for (staged.qsa_indexers, 0..) |q, i| {
        gpu_qsa[i].layer_id = q.layer_id;
        gpu_qsa[i].pool_stride = @intCast(q.pool_stride);
        gpu_qsa[i].n_pool = @intCast(q.n_pool);
        if (q.ring_f32.len > 0 and q.idx_hd > 0 and staged.n_tokens > 0) {
            const lin = mongrelkv.page.linearizeCircularQsaRing(slot.allocator, q.ring_f32, q.idx_hd, staged.n_tokens, 32) catch return error.MongrelKvGeometryMismatch;
            defer if (lin.data.len > 0) slot.allocator.free(lin.data);
            if (lin.rows > 0) {
                const rsh = [_]c_int{ 1, @intCast(lin.rows), @intCast(q.idx_hd) };
                gpu_qsa[i].ring = try hostF32ToMlxChecked(lin.data, &rsh, kv_dtype, s);
            }
        }
        if (q.pooled_f32.len > 0 and q.idx_hd > 0) {
            const psh = [_]c_int{ 1, @intCast(q.n_pool), @intCast(q.idx_hd) };
            gpu_qsa[i].pooled = try hostF32ToMlxChecked(q.pooled_f32, &psh, kv_dtype, s);
        }
    }
    if (staged.ple_conv_f32.len > 0 and staged.ple_conv_rows > 0 and staged.ple_conv_dim > 0) {
        const psh = [_]c_int{ 1, @intCast(staged.ple_conv_rows), @intCast(staged.ple_conv_dim) };
        gpu_ple = try hostF32ToMlxChecked(staged.ple_conv_f32, &psh, kv_dtype, s);
    }

    // Phase 2: Atomic commit into live slot KVCache + SSMCacheEntry.
    // Unpopulated SWA layers remain strictly untouched (empty or `[0, pos_offset)` only).
    for (gpu_kv) |g| {
        var view = try slot.cache.update(g.layer_id, g.k, g.v, s, 0);
        view.deinit();
    }
    if (slot.ssm_entries) |ssm| {
        for (gpu_rec) |*g| {
            const dst: *SSMCacheEntry = &ssm[g.layer_id];
            if (g.conv.ctx != null) {
                _ = mlx.mlx_array_free(dst.conv_state);
                dst.conv_state = g.conv;
                g.conv = .{ .ctx = null };
            }
            if (g.state.ctx != null) {
                _ = mlx.mlx_array_free(dst.ssm_state);
                dst.ssm_state = g.state;
                g.state = .{ .ctx = null };
            }
            dst.initialized = true;
        }
        for (gpu_qsa) |*g| {
            const dst: *SSMCacheEntry = &ssm[g.layer_id];
            transformer_mod.ssmFreeQsaState(dst);
            if (g.ring.ctx != null) {
                dst.aux_state = g.ring;
                g.ring = .{ .ctx = null };
                const sh = mlx.getShape(dst.aux_state);
                dst.qsa_key_rows = if (sh.len >= 2) sh[1] else 0;
            }
            if (g.pooled.ctx != null) {
                dst.qsa_pooled = g.pooled;
                g.pooled = .{ .ctx = null };
                dst.qsa_pooled_blocks = g.n_pool;
            }
            dst.qsa_ratio = g.pool_stride;
            dst.qsa_hist_rows = @intCast(staged.n_tokens);
            dst.initialized = true;
        }
        if (gpu_ple.ctx != null or staged.tok_hist.len > 0) {
            const dst: *SSMCacheEntry = &ssm[staged.ple_layer_id];
            if (gpu_ple.ctx != null) {
                if (dst.aux_state.ctx != null) _ = mlx.mlx_array_free(dst.aux_state);
                dst.aux_state = gpu_ple;
                gpu_ple = .{ .ctx = null };
            }
            if (staged.tok_hist.len > 0) {
                dst.ple_prev = mongrelkv.page.extractPlePrevTail(staged.tok_hist, xfm.config.ngram_size, xfm.config.ngram_eos);
                dst.ple_prev_valid = true;
            }
            dst.initialized = true;
        }
    }

    const hydrated_end: usize = @as(usize, staged.pos_offset) + @as(usize, staged.n_tokens);
    slot.cache.step = hydrated_end;
    if (slot.ssm_entries != null) slot.moe_seq_offset = hydrated_end;

    log.info(
        "[mongrelkv] hydrated {s}_v{d} tokens={d} pos_offset={d} kv_layers={d} rec_layers={d} sparse_swa={}\n",
        .{ @tagName(staged.format), staged.version, staged.n_tokens, staged.pos_offset, staged.kv_layers.len, staged.recurrent_layers.len, staged.sparse_swa_compacted },
    );

    return if (staged.pos_offset > 0) slot.full_prompt[staged.pos_offset..] else slot.full_prompt;
}
