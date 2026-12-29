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
    // Unpopulated SWA layers remain strictly untouched (empty or `[0, pos_offset)` only),
    // and expired pre-window SWA layers (when `staged.n_tokens >= sliding_window`) are cleared.
    for (gpu_kv) |g| {
        var view = try slot.cache.update(g.layer_id, g.k, g.v, s, 0);
        view.deinit();
    }
    if (staged.format == .mkkv and staged.pos_offset > 0 and xfm.config.has_sliding_window and xfm.config.sliding_window > 0 and staged.n_tokens >= xfm.config.sliding_window) {
        const concrete: usize = @intCast(xfm.config.num_hidden_layers -| xfm.config.num_kv_shared_layers);
        const cap = @min(concrete, slot.cache.entries.len);
        for (0..cap) |li| {
            if (xfm.config.isGlobalLayer(@intCast(li))) continue;
            var is_populated = false;
            for (gpu_kv) |g| {
                if (g.layer_id == li) {
                    is_populated = true;
                    break;
                }
            }
            if (!is_populated) {
                transformer_mod.resetKVEntry(&slot.cache.entries[li]);
            }
        }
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

/// Copy an MLX array on stream `s` into an owned contiguous host FP32 slice, verifying finiteness.
fn mlxToHostF32Checked(
    allocator: std.mem.Allocator,
    arr: mlx.mlx_array,
    s: mlx.mlx_stream,
) ![]f32 {
    if (arr.ctx == null) return error.MongrelKvGeometryMismatch;
    var f32_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32_arr);
    try mlx.check(mlx.mlx_astype(&f32_arr, arr, .float32, s));
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, f32_arr, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const n: usize = mlx.mlx_array_size(contig);
    const ptr = mlx.mlx_array_data_float32(contig) orelse return error.MongrelKvGeometryMismatch;
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    for (0..n) |i| {
        const v = ptr[i];
        if (!std.math.isFinite(v)) return error.MongrelKvNonFinite;
        out[i] = v;
    }
    return out;
}

/// Extract live global KV layers from a populated MLX slot into canonical `.mkkv` v1/v2 wire bytes.
/// Only supports dense (unquantized) slot KV caches; quantized live KV caches fail closed.
pub fn extractSlotMkkv(
    allocator: std.mem.Allocator,
    xfm: *Transformer,
    slot: *Slot,
    version: u16,
    scope: @import("mongrelkv_c").mk_mkkv_scope_t,
    default_quant: mongrelkv.MkkvQuantKind,
    last_layer_q8: bool,
    strict_bolt_geometry: bool,
) ![]u8 {
    if (slot.cache.config.scheme != .off) return error.MongrelKvUnsupportedArchitecture;
    const s = xfm.s;
    const concrete: usize = @intCast(xfm.config.num_hidden_layers -| xfm.config.num_kv_shared_layers);
    const cap = @min(concrete, slot.cache.entries.len);

    var layers: std.ArrayList(mongrelkv.MkkvExtractLayer) = .empty;
    defer {
        for (layers.items) |l| {
            allocator.free(l.k_bhtd);
            allocator.free(l.v_bhtd);
        }
        layers.deinit(allocator);
    }

    var n_tokens: u32 = 0;
    var n_kv_heads: u16 = 0;
    for (0..cap) |li| {
        if (!xfm.config.isGlobalLayer(@intCast(li))) continue;
        const entry = &slot.cache.entries[li];
        if (!entry.initialized or entry.offset == 0 or entry.key_view.ctx == null or entry.value_view.ctx == null) {
            return error.MongrelKvGeometryMismatch;
        }
        const sh = mlx.getShape(entry.key_view);
        if (sh.len != 4 or sh[0] != 1) return error.MongrelKvGeometryMismatch;
        const h: u16 = @intCast(sh[1]);
        const t: u32 = @intCast(sh[2]);
        const d: u16 = @intCast(sh[3]);
        if (n_tokens == 0) {
            n_tokens = t;
            n_kv_heads = h;
        } else if (t != n_tokens or h != n_kv_heads) {
            return error.MongrelKvGeometryMismatch;
        }
        const k_host = try mlxToHostF32Checked(allocator, entry.key_view, s);
        errdefer allocator.free(k_host);
        const v_host = try mlxToHostF32Checked(allocator, entry.value_view, s);
        errdefer allocator.free(v_host);
        try layers.append(allocator, .{
            .layer_id = @intCast(li),
            .head_dim = d,
            .is_global = true,
            .quant = default_quant,
            .k_bhtd = k_host,
            .v_bhtd = v_host,
        });
    }
    if (layers.items.len == 0) return error.MongrelKvGeometryMismatch;
    if (version == 2 and last_layer_q8) {
        layers.items[layers.items.len - 1].quant = .int8_g32;
    }
    return mongrelkv.encodeMkkvFromBhtd(allocator, version, scope, default_quant, n_tokens, n_kv_heads, layers.items, strict_bolt_geometry);
}

/// Extract live Qwen4 hybrid slot state (QSA KV + indexer ring/pooled + GDN conv/state + PLE)
/// into canonical `MHSP` v1 (`fp32`) or v2 (`int8_g32` `rec8` / `bf16`) wire bytes.
pub fn extractSlotMhsp(
    allocator: std.mem.Allocator,
    xfm: *Transformer,
    slot: *Slot,
    tok_hist: []const i32,
    last_h_nextn_f32: []const f32,
    meta: mongrelkv.HybridEnvelopeMeta,
) ![]u8 {
    if (!xfm.config.isQwen4()) return error.MongrelKvUnsupportedArchitecture;
    if (slot.cache.config.scheme != .off) return error.MongrelKvUnsupportedArchitecture;
    const ssm = slot.ssm_entries orelse return error.MongrelKvUnsupportedArchitecture;
    const s = xfm.s;
    const n_layers: usize = @intCast(xfm.config.num_hidden_layers);
    if (n_layers > slot.cache.entries.len or n_layers > ssm.len) return error.MongrelKvGeometryMismatch;

    var kv_list: std.ArrayList(mongrelkv.StagedKvLayer) = .empty;
    defer {
        for (kv_list.items) |*l| l.deinit(allocator);
        kv_list.deinit(allocator);
    }
    var idx_list: std.ArrayList(mongrelkv.StagedQsaIndexer) = .empty;
    defer {
        for (idx_list.items) |*q| q.deinit(allocator);
        idx_list.deinit(allocator);
    }
    var rec_list: std.ArrayList(mongrelkv.StagedRecurrentLayer) = .empty;
    defer {
        for (rec_list.items) |*r| r.deinit(allocator);
        rec_list.deinit(allocator);
    }

    var ple_conv_f32: []f32 = &.{};
    defer if (ple_conv_f32.len > 0) allocator.free(ple_conv_f32);
    const ple_idx: u32 = if (xfm.config.ple_layer_idx >= 0) @intCast(xfm.config.ple_layer_idx) else 0;
    const ring_entries: usize = 64;
    const idx_hd: usize = @intCast(xfm.config.indexer_head_dim);

    for (0..n_layers) |li| {
        const lid: u32 = @intCast(li);
        if (xfm.config.isLinearLayer(lid)) {
            const e = &ssm[li];
            if (!e.initialized or e.conv_state.ctx == null or e.ssm_state.ctx == null) return error.MongrelKvGeometryMismatch;
            const conv = try mlxToHostF32Checked(allocator, e.conv_state, s);
            errdefer allocator.free(conv);
            const state = try mlxToHostF32Checked(allocator, e.ssm_state, s);
            errdefer allocator.free(state);
            try rec_list.append(allocator, .{
                .layer_id = lid,
                .conv_rows = xfm.config.linear_conv_kernel_dim -| 1,
                .conv_dim = 2 * xfm.config.linear_num_key_heads * xfm.config.linear_key_head_dim + xfm.config.linear_num_value_heads * xfm.config.linear_value_head_dim,
                .conv_f32 = conv,
                .state_d0 = xfm.config.linear_num_value_heads,
                .state_d1 = xfm.config.linear_value_head_dim,
                .state_d2 = xfm.config.linear_key_head_dim,
                .state_f32 = state,
            });
            if (xfm.config.ple_layer_idx >= 0 and lid == ple_idx and e.aux_state.ctx != null) {
                ple_conv_f32 = try mlxToHostF32Checked(allocator, e.aux_state, s);
            }
        } else {
            const ce = &slot.cache.entries[li];
            if (!ce.initialized or ce.key_view.ctx == null or ce.value_view.ctx == null) return error.MongrelKvGeometryMismatch;
            const k_host = try mlxToHostF32Checked(allocator, ce.key_view, s);
            errdefer allocator.free(k_host);
            const v_host = try mlxToHostF32Checked(allocator, ce.value_view, s);
            errdefer allocator.free(v_host);
            try kv_list.append(allocator, .{
                .layer_id = lid,
                .is_global = true,
                .n_kv_heads = xfm.config.num_key_value_heads,
                .n_tokens = meta.n_pos,
                .head_dim = xfm.config.layerHeadDim(lid),
                .k_bhtd = k_host,
                .v_bhtd = v_host,
            });
            const e = &ssm[li];
            if (idx_hd > 0 and e.aux_state.ctx != null) {
                const raw_lin = try mlxToHostF32Checked(allocator, e.aux_state, s);
                defer allocator.free(raw_lin);
                const lin_rows: usize = raw_lin.len / idx_hd;
                const ring = try allocator.alloc(f32, ring_entries * idx_hd);
                errdefer allocator.free(ring);
                @memset(ring, 0.0);
                const take = @min(lin_rows, @min(@as(usize, meta.n_pos), ring_entries));
                const start_pos: usize = @as(usize, meta.n_pos) - take;
                for (0..take) |m| {
                    const src_row = lin_rows - take + m;
                    const dst_slot = (start_pos + m) & (ring_entries - 1);
                    @memcpy(ring[dst_slot * idx_hd .. (dst_slot + 1) * idx_hd], raw_lin[src_row * idx_hd .. (src_row + 1) * idx_hd]);
                }
                const pooled: []f32 = if (e.qsa_pooled.ctx != null) try mlxToHostF32Checked(allocator, e.qsa_pooled, s) else &.{};
                errdefer if (pooled.len > 0) allocator.free(pooled);
                try idx_list.append(allocator, .{
                    .layer_id = lid,
                    .idx_hd = @intCast(idx_hd),
                    .pool_stride = @intCast(e.qsa_ratio),
                    .n_pool = @intCast(e.qsa_pooled_blocks),
                    .ring_f32 = ring,
                    .pooled_f32 = pooled,
                });
            }
        }
    }

    const hdr: @import("mongrelkv_c").mk_mhsp_header_t = .{
        .hidden = xfm.config.hidden_size,
        .n_layers = xfm.config.num_hidden_layers,
        .n_qsa = @intCast(kv_list.items.len),
        .n_gdn = @intCast(rec_list.items.len),
        .n_kv_heads = xfm.config.num_key_value_heads,
        .head_dim = xfm.config.head_dim,
        .idx_hd = xfm.config.indexer_head_dim,
        .idx_kpool = xfm.config.indexer_compress_ratio,
        .ple_index = ple_idx,
        .hc = xfm.config.hc_count,
        .gdn_nk = xfm.config.linear_num_key_heads,
        .gdn_nv = xfm.config.linear_num_value_heads,
        .gdn_dk = xfm.config.linear_key_head_dim,
        .gdn_dv = xfm.config.linear_value_head_dim,
        .gdn_dconv = xfm.config.linear_conv_kernel_dim,
        .ple_conv_k = xfm.config.ple_conv_kernel,
        .ple_ngram = xfm.config.ngram_size,
        .vocab = xfm.config.vocab_size,
        .kv_type = @intFromEnum(meta.kv_type),
        .has_mtp = 0,
        .enable_thinking = 0,
        .reserved = 0,
    };

    return mongrelkv.encodeMhspFromHost(allocator, .{
        .meta = meta,
        .header = hdr,
        .kv_layers = kv_list.items,
        .qsa_indexers = idx_list.items,
        .recurrent_layers = rec_list.items,
        .ple_conv_f32 = ple_conv_f32,
        .tok_hist = tok_hist,
        .last_h_nextn_f32 = last_h_nextn_f32,
    });
}

/// Extract live Cascade 3 / Nemotron-H hybrid slot state (Mamba-2 conv/SSM + NoPE attention KV)
/// into canonical `CHSP` v1 (`fp32`) or v2 (`int8_g32` `rec8` / `bf16`) wire bytes.
pub fn extractSlotChsp(
    allocator: std.mem.Allocator,
    xfm: *Transformer,
    slot: *Slot,
    last_hidden_f32: []const f32,
    position_contract: []const u8,
    meta: mongrelkv.HybridEnvelopeMeta,
) ![]u8 {
    const is_nemotron = std.mem.eql(u8, xfm.config.model_type, "nemotron_h") or
        std.mem.eql(u8, xfm.config.model_type, "nemotron_h_puzzle") or
        std.mem.eql(u8, xfm.config.model_type, "nemotron_h_omni");
    if (!is_nemotron) return error.MongrelKvUnsupportedArchitecture;
    if (slot.cache.config.scheme != .off) return error.MongrelKvUnsupportedArchitecture;
    const ssm = slot.ssm_entries orelse return error.MongrelKvUnsupportedArchitecture;
    const s = xfm.s;
    const n_layers: usize = @intCast(xfm.config.num_hidden_layers);
    if (n_layers > slot.cache.entries.len or n_layers > ssm.len or n_layers > xfm.config.layer_block_types.len) {
        return error.MongrelKvGeometryMismatch;
    }

    var rec_list: std.ArrayList(mongrelkv.StagedRecurrentLayer) = .empty;
    defer {
        for (rec_list.items) |*r| r.deinit(allocator);
        rec_list.deinit(allocator);
    }
    var kv_list: std.ArrayList(mongrelkv.StagedKvLayer) = .empty;
    defer {
        for (kv_list.items) |*l| l.deinit(allocator);
        kv_list.deinit(allocator);
    }
    var pattern = try allocator.alloc(u8, n_layers);
    defer allocator.free(pattern);

    const ssm_inner: u32 = xfm.config.mamba_num_heads * xfm.config.mamba_head_dim;
    const conv_dim: u32 = ssm_inner + 2 * xfm.config.mamba_n_groups * xfm.config.ssm_state_size;

    for (0..n_layers) |li| {
        switch (xfm.config.layer_block_types[li]) {
            .mamba2 => {
                pattern[li] = 'M';
                const e = &ssm[li];
                if (!e.initialized or e.conv_state.ctx == null or e.ssm_state.ctx == null) return error.MongrelKvGeometryMismatch;
                const conv = try mlxToHostF32Checked(allocator, e.conv_state, s);
                errdefer allocator.free(conv);
                const state = try mlxToHostF32Checked(allocator, e.ssm_state, s);
                errdefer allocator.free(state);
                try rec_list.append(allocator, .{
                    .layer_id = @intCast(li),
                    .conv_rows = xfm.config.mamba_conv_kernel -| 1,
                    .conv_dim = conv_dim,
                    .conv_f32 = conv,
                    .state_d0 = xfm.config.mamba_num_heads,
                    .state_d1 = xfm.config.mamba_head_dim,
                    .state_d2 = xfm.config.ssm_state_size,
                    .state_f32 = state,
                });
            },
            .attention => {
                pattern[li] = '*';
                const ce = &slot.cache.entries[li];
                if (!ce.initialized or ce.key_view.ctx == null or ce.value_view.ctx == null) return error.MongrelKvGeometryMismatch;
                const k_host = try mlxToHostF32Checked(allocator, ce.key_view, s);
                errdefer allocator.free(k_host);
                const v_host = try mlxToHostF32Checked(allocator, ce.value_view, s);
                errdefer allocator.free(v_host);
                try kv_list.append(allocator, .{
                    .layer_id = @intCast(li),
                    .is_global = true,
                    .n_kv_heads = xfm.config.num_key_value_heads,
                    .n_tokens = meta.n_pos,
                    .head_dim = xfm.config.head_dim,
                    .k_bhtd = k_host,
                    .v_bhtd = v_host,
                });
            },
            else => {
                pattern[li] = 'E';
            },
        }
    }

    const hdr: @import("mongrelkv_c").mk_chsp_header_t = .{
        .hidden = xfm.config.hidden_size,
        .n_mamba = @intCast(rec_list.items.len),
        .n_attn = @intCast(kv_list.items.len),
        .n_heads = xfm.config.num_attention_heads,
        .n_kv_heads = xfm.config.num_key_value_heads,
        .head_dim = xfm.config.head_dim,
        .rope_dim = 0,
        .ssm_conv_kernel = xfm.config.mamba_conv_kernel,
        .ssm_inner_size = ssm_inner,
        .ssm_n_groups = xfm.config.mamba_n_groups,
        .ssm_state_size = xfm.config.ssm_state_size,
        .ssm_n_heads = xfm.config.mamba_num_heads,
        .ssm_head_dim = xfm.config.mamba_head_dim,
        .kv_type = @intFromEnum(meta.kv_type),
        .last_hidden_valid = if (last_hidden_f32.len > 0) 1 else 0,
        .position_contract = null,
        .position_contract_len = 0,
        .layer_pattern = null,
        .layer_pattern_len = 0,
    };

    return mongrelkv.encodeChspFromHost(allocator, .{
        .meta = meta,
        .header = hdr,
        .position_contract = position_contract,
        .layer_pattern = pattern,
        .recurrent_layers = rec_list.items,
        .kv_layers = kv_list.items,
        .last_hidden_f32 = last_hidden_f32,
    });
}
