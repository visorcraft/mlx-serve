//! MLX engine adapter for two-phase atomic MongrelKV page hydration (`MKKV` v1/v2,
//! `MHSP` v1/v2, `CHSP` v1/v2) into per-slot `KVCache` and `SSMCacheEntry` GPU tensors,
//! with parallel BF16 deferred upload + single batched `mlx_eval`, bounded LRU GPU
//! hydrated cache, pure-GQA partial-overlap slice-injection, transactional rollback,
//! batched GPU extraction, and startup op warmup.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const os_mutex = @import("../../sdk/util/os_mutex.zig");
const mongrelkv = @import("../../sdk/mongrelkv/root.zig");
const mongrelkv_shared = @import("../../sdk/mongrelkv_shared.zig");
const transformer_mod = @import("transformer.zig");
const Slot = @import("slot.zig").Slot;
const log = @import("../../sdk/util/log.zig");

const Transformer = transformer_mod.Transformer;
const SSMCacheEntry = transformer_mod.SSMCacheEntry;

pub const DEFAULT_GPU_CACHE_MAX_BYTES: usize = mongrelkv.DEFAULT_GPU_HYDRATED_CACHE_MAX_BYTES;
pub const DEFAULT_GPU_CACHE_MAX_ENTRIES: usize = mongrelkv.DEFAULT_GPU_HYDRATED_CACHE_MAX_ENTRIES;

fn dtypeByteWidth(dt: mlx.mlx_dtype) usize {
    return switch (dt) {
        .bfloat16, .float16, .uint16, .int16 => 2,
        .float32, .uint32, .int32 => 4,
        .float64, .uint64, .int64, .complex64 => 8,
        else => 1,
    };
}

fn retainArray(src: mlx.mlx_array) !mlx.mlx_array {
    if (src.ctx == null) return .{ .ctx = null };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_set(&out, src));
    return out;
}

fn appendEvalHandle(eval_vec: mlx.mlx_vector_array, arr: mlx.mlx_array) !void {
    if (arr.ctx != null) {
        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, arr));
    }
}

/// Upload a pre-validated finite host BF16 (`u16`) slice as a deferred MLX array of `target_dtype`.
/// When `target_dtype == .bfloat16` this performs zero FP32 copy and zero GPU cast; evaluation
/// runs once in a single batched `mlx_eval`.
fn hostBf16ToMlxDeferred(
    data: []const u16,
    shape: []const c_int,
    target_dtype: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (target_dtype == .float16) {
        for (data) |bits| {
            const v = mongrelkv.bf16ToF32(bits);
            if (!std.math.isFinite(v) or @abs(v) > 65504.0) return error.MongrelKvNonFinite;
        }
    }
    const bf16_arr = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .bfloat16);
    if (bf16_arr.ctx == null) return error.OutOfMemory;
    if (target_dtype == .bfloat16) return bf16_arr;
    defer _ = mlx.mlx_array_free(bf16_arr);
    var cast = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cast);
    try mlx.check(mlx.mlx_astype(&cast, bf16_arr, target_dtype, s));
    return cast;
}

/// Upload a pre-validated finite host FP32 slice as a deferred MLX array of `target_dtype`
/// (evaluated together in one batched `mlx_eval`).
fn hostF32ToMlxDeferred(
    allocator: std.mem.Allocator,
    data: []const f32,
    shape: []const c_int,
    target_dtype: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (target_dtype == .float32) {
        const arr = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32);
        if (arr.ctx == null) return error.OutOfMemory;
        return arr;
    }
    if (target_dtype == .bfloat16) {
        const bf16_buf = try allocator.alloc(u16, data.len);
        defer allocator.free(bf16_buf);
        mongrelkv.f32SliceToBf16Checked(data, bf16_buf) catch return error.MongrelKvNonFinite;
        const arr = mlx.mlx_array_new_data(bf16_buf.ptr, shape.ptr, @intCast(shape.len), .bfloat16);
        if (arr.ctx == null) return error.OutOfMemory;
        return arr;
    }
    if (target_dtype == .float16) {
        for (data) |v| {
            if (!std.math.isFinite(v) or @abs(v) > 65504.0) return error.MongrelKvNonFinite;
        }
    }
    const f32_arr = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32);
    if (f32_arr.ctx == null) return error.OutOfMemory;
    defer _ = mlx.mlx_array_free(f32_arr);
    var cast = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cast);
    try mlx.check(mlx.mlx_astype(&cast, f32_arr, target_dtype, s));
    return cast;
}

/// Prefill `[start..end)` into `slot.cache` when `pos_offset > existing_prefix` for a global-only
/// `MKKV` page so SWA layers hold the exact unpolluted system prompt prefix before sparse global injection.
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

const GpuCacheKey = struct {
    model_ptr: usize,
    isolation_salt: [mongrelkv.security.MONGRELKV_SALT_PREFIX.len + 64]u8,
    page_sha256: [64]u8,
    page_crc32: u32,
    pos_offset: u32,
    captured_token_origin: u32,
    kv_dtype: mlx.mlx_dtype,
    ssm_dtype: mlx.mlx_dtype,

    fn toResidencyKey(self: *const GpuCacheKey) mongrelkv.HydratedResidencyKey {
        return .{
            .model_ptr = self.model_ptr,
            .isolation_salt = self.isolation_salt,
            .page_sha256 = self.page_sha256,
            .page_crc32 = self.page_crc32,
            .pos_offset = self.pos_offset,
            .captured_token_origin = self.captured_token_origin,
            .kv_dtype_id = @intCast(@intFromEnum(self.kv_dtype)),
            .ssm_dtype_id = @intCast(@intFromEnum(self.ssm_dtype)),
        };
    }

    fn eql(a: *const GpuCacheKey, b: *const GpuCacheKey) bool {
        return a.model_ptr == b.model_ptr and
            a.page_crc32 == b.page_crc32 and
            a.pos_offset == b.pos_offset and
            a.captured_token_origin == b.captured_token_origin and
            a.kv_dtype == b.kv_dtype and
            a.ssm_dtype == b.ssm_dtype and
            std.mem.eql(u8, &a.page_sha256, &b.page_sha256) and
            std.mem.eql(u8, &a.isolation_salt, &b.isolation_salt);
    }
};

const GpuCacheEntry = struct {
    key: GpuCacheKey,
    kv: []StagedGpuKv,
    rec: []StagedGpuRec,
    qsa: []StagedGpuQsa,
    ple: mlx.mlx_array = .{ .ctx = null },
    bytes: usize,
    last_used: u64,

    fn deinit(self: *GpuCacheEntry, allocator: std.mem.Allocator) void {
        for (self.kv) |g| {
            if (g.k.ctx != null) _ = mlx.mlx_array_free(g.k);
            if (g.v.ctx != null) _ = mlx.mlx_array_free(g.v);
        }
        allocator.free(self.kv);
        for (self.rec) |g| {
            if (g.conv.ctx != null) _ = mlx.mlx_array_free(g.conv);
            if (g.state.ctx != null) _ = mlx.mlx_array_free(g.state);
        }
        allocator.free(self.rec);
        for (self.qsa) |g| {
            if (g.ring.ctx != null) _ = mlx.mlx_array_free(g.ring);
            if (g.pooled.ctx != null) _ = mlx.mlx_array_free(g.pooled);
        }
        allocator.free(self.qsa);
        if (self.ple.ctx != null) _ = mlx.mlx_array_free(self.ple);
    }
};

const HydratedGpuCache = struct {
    mu: os_mutex.Mutex = .{},
    entries: std.ArrayList(GpuCacheEntry) = .empty,
    total_bytes: usize = 0,
    max_bytes: usize = DEFAULT_GPU_CACHE_MAX_BYTES,
    max_entries: usize = DEFAULT_GPU_CACHE_MAX_ENTRIES,
    clock: u64 = 0,

    fn lookupRetained(
        self: *HydratedGpuCache,
        key: *const GpuCacheKey,
        out_kv: []StagedGpuKv,
        out_rec: []StagedGpuRec,
        out_qsa: []StagedGpuQsa,
        out_ple: *mlx.mlx_array,
    ) !bool {
        self.mu.lock();
        defer self.mu.unlock();
        for (self.entries.items) |*e| {
            if (!e.key.eql(key)) continue;
            if (e.kv.len != out_kv.len or e.rec.len != out_rec.len or e.qsa.len != out_qsa.len) return false;
            for (e.kv, 0..) |g, i| {
                out_kv[i].layer_id = g.layer_id;
                out_kv[i].k = try retainArray(g.k);
                out_kv[i].v = try retainArray(g.v);
            }
            for (e.rec, 0..) |g, i| {
                out_rec[i].layer_id = g.layer_id;
                out_rec[i].conv = try retainArray(g.conv);
                out_rec[i].state = try retainArray(g.state);
            }
            for (e.qsa, 0..) |g, i| {
                out_qsa[i].layer_id = g.layer_id;
                out_qsa[i].pool_stride = g.pool_stride;
                out_qsa[i].n_pool = g.n_pool;
                out_qsa[i].ring = try retainArray(g.ring);
                out_qsa[i].pooled = try retainArray(g.pooled);
            }
            out_ple.* = try retainArray(e.ple);
            self.clock += 1;
            e.last_used = self.clock;
            return true;
        }
        return false;
    }

    fn insertRetained(
        self: *HydratedGpuCache,
        key: GpuCacheKey,
        src_kv: []const StagedGpuKv,
        src_rec: []const StagedGpuRec,
        src_qsa: []const StagedGpuQsa,
        src_ple: mlx.mlx_array,
        bytes: usize,
    ) void {
        if (bytes == 0 or bytes > self.max_bytes or self.max_entries == 0) return;
        const a = std.heap.c_allocator;

        const kv_copy = a.alloc(StagedGpuKv, src_kv.len) catch return;
        for (kv_copy) |*g| g.* = .{ .layer_id = 0 };
        const rec_copy = a.alloc(StagedGpuRec, src_rec.len) catch {
            a.free(kv_copy);
            return;
        };
        for (rec_copy) |*g| g.* = .{ .layer_id = 0 };
        const qsa_copy = a.alloc(StagedGpuQsa, src_qsa.len) catch {
            a.free(kv_copy);
            a.free(rec_copy);
            return;
        };
        for (qsa_copy) |*g| g.* = .{ .layer_id = 0 };

        var entry: GpuCacheEntry = .{
            .key = key,
            .kv = kv_copy,
            .rec = rec_copy,
            .qsa = qsa_copy,
            .ple = .{ .ctx = null },
            .bytes = bytes,
            .last_used = 0,
        };
        var ok = false;
        defer if (!ok) entry.deinit(a);

        for (src_kv, 0..) |g, i| {
            entry.kv[i].layer_id = g.layer_id;
            entry.kv[i].k = retainArray(g.k) catch return;
            entry.kv[i].v = retainArray(g.v) catch return;
        }
        for (src_rec, 0..) |g, i| {
            entry.rec[i].layer_id = g.layer_id;
            entry.rec[i].conv = retainArray(g.conv) catch return;
            entry.rec[i].state = retainArray(g.state) catch return;
        }
        for (src_qsa, 0..) |g, i| {
            entry.qsa[i].layer_id = g.layer_id;
            entry.qsa[i].pool_stride = g.pool_stride;
            entry.qsa[i].n_pool = g.n_pool;
            entry.qsa[i].ring = retainArray(g.ring) catch return;
            entry.qsa[i].pooled = retainArray(g.pooled) catch return;
        }
        entry.ple = retainArray(src_ple) catch return;

        self.mu.lock();
        defer self.mu.unlock();
        const registry = mongrelkv_shared.hydratedRegistry();

        // Replace an existing matching key in-place so replacement cannot fail with OOM
        // and never drops an active residency lease on that key.
        for (self.entries.items) |*e| {
            if (e.key.eql(&key)) {
                self.clock += 1;
                entry.last_used = self.clock;
                var old = e.*;
                self.total_bytes -|= old.bytes;
                e.* = entry;
                self.total_bytes += bytes;
                old.deinit(a);
                registry.record(key.toResidencyKey());
                ok = true;
                return;
            }
        }
        while (self.entries.items.len > 0 and (self.total_bytes + bytes > self.max_bytes or self.entries.items.len >= self.max_entries)) {
            // Select the least-recently-used unpinned entry without transiently removing any
            // other entry from the residency registry.
            var tried: [64]bool = @splat(false);
            var victim_idx: ?usize = null;
            while (true) {
                var best_idx: ?usize = null;
                var best_ts: u64 = std.math.maxInt(u64);
                for (self.entries.items, 0..) |e, idx| {
                    if (idx < tried.len and tried[idx]) continue;
                    if (e.last_used < best_ts) {
                        best_ts = e.last_used;
                        best_idx = idx;
                    }
                }
                const cand = best_idx orelse break;
                const rkey = self.entries.items[cand].key.toResidencyKey();
                if (registry.tryRemoveIfUnpinned(&rkey)) {
                    victim_idx = cand;
                    break;
                }
                if (cand < tried.len) tried[cand] = true else break;
            }
            if (victim_idx) |idx| {
                var victim = self.entries.orderedRemove(idx);
                self.total_bytes -|= victim.bytes;
                victim.deinit(a);
            } else {
                // Every resident entry is currently pinned by an in-flight request; keep them resident
                // and skip caching this new entry rather than breaking an active residency lease.
                return;
            }
        }
        self.clock += 1;
        entry.last_used = self.clock;
        self.entries.append(a, entry) catch return;
        self.total_bytes += bytes;
        registry.record(key.toResidencyKey());
        ok = true;
    }

    fn invalidateModel(self: *HydratedGpuCache, model_ptr: usize) void {
        const a = std.heap.c_allocator;
        self.mu.lock();
        defer self.mu.unlock();
        var i: usize = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            if (self.entries.items[i].key.model_ptr == model_ptr) {
                var victim = self.entries.orderedRemove(i);
                self.total_bytes -|= victim.bytes;
                victim.deinit(a);
            }
        }
        mongrelkv_shared.hydratedRegistry().invalidateModel(model_ptr);
    }

    fn clearAll(self: *HydratedGpuCache) void {
        const a = std.heap.c_allocator;
        self.mu.lock();
        defer self.mu.unlock();
        for (self.entries.items) |*e| e.deinit(a);
        self.entries.clearAndFree(a);
        self.total_bytes = 0;
        mongrelkv_shared.hydratedRegistry().clearAll();
    }
};

var g_gpu_cache: HydratedGpuCache = .{};

/// Release all cached hydrated GPU tensors bound to `xfm` before the model is destroyed.
pub fn invalidateModelCache(xfm: *const Transformer) void {
    g_gpu_cache.invalidateModel(@intFromPtr(xfm));
}

pub fn invalidateAllHydratedCaches() void {
    g_gpu_cache.clearAll();
}

/// Transactional rollback helper: restores `slot.cache` to `rollback_step` (or fully scrubs
/// every touched KV entry if `rollback_step == 0` or truncation fails) so a mid-loop
/// `slot.cache.update` failure never leaves half-hydrated state visible.
fn rollbackSlotHydration(
    slot: *Slot,
    s: mlx.mlx_stream,
    rollback_step: usize,
    prefilled_prefix: bool,
    written_kv: []const StagedGpuKv,
) void {
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    if (rollback_step == 0) {
        if (prefilled_prefix) {
            for (slot.cache.entries) |*e| transformer_mod.resetKVEntry(e);
        } else {
            for (written_kv) |g| {
                if (g.layer_id < slot.cache.entries.len) {
                    transformer_mod.resetKVEntry(&slot.cache.entries[g.layer_id]);
                }
            }
        }
        slot.cache.step = 0;
        slot.moe_seq_offset = 0;
        return;
    }
    slot.cache.truncate(rollback_step, s) catch {
        for (slot.cache.entries) |*e| transformer_mod.resetKVEntry(e);
        slot.cache.step = 0;
        slot.moe_seq_offset = 0;
        return;
    };
    if (mlx.errorPending() and !had_error) {
        mlx.dropLatchedErrorUnless(had_error);
        for (slot.cache.entries) |*e| transformer_mod.resetKVEntry(e);
        slot.cache.step = 0;
        slot.moe_seq_offset = 0;
        return;
    }
    if (slot.ssm_entries != null) slot.moe_seq_offset = rollback_step;
}

/// Slice `[slice_start .. slice_start + slice_len)` along the sequence axis (dim 2) of each
/// materialized `[1, H, T, D]` KV tensor in `gpu_kv`, evaluating all slices in one batched `mlx_eval`.
fn sliceGpuKvInPlace(
    gpu_kv: []StagedGpuKv,
    staged: *const mongrelkv.StagedHydration,
    slice_start: u32,
    slice_len: u32,
    s: mlx.mlx_stream,
) !void {
    const eval_vec = mlx.mlx_vector_array_new();
    if (eval_vec.ctx == null) return error.OutOfMemory;
    defer _ = mlx.mlx_vector_array_free(eval_vec);

    const st_t: c_int = @intCast(slice_start);
    const sp_t: c_int = @intCast(slice_start + slice_len);
    const strides = [_]c_int{ 1, 1, 1, 1 };

    for (gpu_kv, 0..) |*g, i| {
        const l = staged.kv_layers[i];
        const start = [_]c_int{ 0, 0, st_t, 0 };
        const stop = [_]c_int{ 1, @intCast(l.n_kv_heads), sp_t, @intCast(l.head_dim) };

        var k_sl = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(k_sl);
        try mlx.check(mlx.mlx_slice(&k_sl, g.k, &start, 4, &stop, 4, &strides, 4, s));

        var v_sl = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(v_sl);
        try mlx.check(mlx.mlx_slice(&v_sl, g.v, &start, 4, &stop, 4, &strides, 4, s));

        try appendEvalHandle(eval_vec, k_sl);
        try appendEvalHandle(eval_vec, v_sl);

        _ = mlx.mlx_array_free(g.k);
        _ = mlx.mlx_array_free(g.v);
        g.k = k_sl;
        g.v = v_sl;
    }
    if (mlx.mlx_vector_array_size(eval_vec) > 0) {
        try mlx.check(mlx.mlx_eval(eval_vec));
    }
}

/// Two-phase atomic GPU hydration on the inference thread starting from an empty slot cache.
pub fn hydrateSlot(
    xfm: *Transformer,
    slot: *Slot,
    staged: *const mongrelkv.StagedHydration,
    pinned_sha256: []const u8,
    pinned_crc32: u32,
) ![]const u32 {
    return hydrateSlotWithPrefix(xfm, slot, staged, pinned_sha256, pinned_crc32, 0);
}

/// Two-phase atomic GPU hydration supporting cold miss, salted prefix restore, pure-GQA
/// partial-overlap slice-injection (`pos_offset < existing_prefix < pos_offset + n_tokens`),
/// and full-coverage skip (`existing_prefix >= pos_offset + n_tokens`).
/// Re-verifies scheduler-pinned SHA-256 + CRC32 (TOCTOU guard), reuses bounded GPU hydrated
/// cache entries or stages ALL GPU buffers in one batched `mlx_eval`, and rolls back/scrubs
/// `slot.cache` transactionally if any mid-loop `slot.cache.update` fails.
pub fn hydrateSlotWithPrefix(
    xfm: *Transformer,
    slot: *Slot,
    staged: *const mongrelkv.StagedHydration,
    pinned_sha256: []const u8,
    pinned_crc32: u32,
    existing_prefix: usize,
) ![]const u32 {
    // Phase 1A: Worker-side TOCTOU re-verification before any GPU work.
    staged.verifyStagedIntegrity(pinned_sha256, pinned_crc32) catch return error.MongrelKvToctouMismatch;

    if (existing_prefix > std.math.maxInt(u32)) return error.MongrelKvUnsupportedPosOffset;
    const plan = staged.slicePlan(@intCast(existing_prefix)) catch return error.MongrelKvUnsupportedPosOffset;

    if (plan.kind == .already_covered) {
        if (slot.cache.step != existing_prefix) return error.MongrelKvGeometryMismatch;
        const prompt_covered = existing_prefix - @as(usize, staged.n_tokens);
        if (prompt_covered >= slot.full_prompt.len) return error.MongrelKvPromptTooShort;
        log.info(
            "[mongrelkv] hot-prefix covered {s}_v{d} tokens={d} existing_prefix={d} (0 KV writes)\n",
            .{ @tagName(staged.format), staged.version, staged.n_tokens, existing_prefix },
        );
        return slot.full_prompt[prompt_covered..];
    }

    if (staged.pos_offset > 0) {
        if (staged.format != .mkkv) return error.MongrelKvUnsupportedPosOffset;
        if (slot.full_prompt.len <= staged.pos_offset) return error.MongrelKvPromptTooShort;
        if (slot.vision_embeddings != null) return error.MongrelKvUnsupportedPosOffset;
    }

    const s = xfm.s;
    const kv_dtype: mlx.mlx_dtype = xfm.config.actDtype();
    const ssm_dtype: mlx.mlx_dtype = if (staged.format == .mhsp) xfm.config.ssmStateDtype() else .float32;
    const is_partial = plan.kind == .partial_slice;
    const expected_layer_offset: usize = if (is_partial) existing_prefix else staged.pos_offset;

    // Validate static bounds BEFORE any prefix prefill or GPU allocation.
    for (staged.kv_layers) |l| {
        if (l.layer_id >= slot.cache.entries.len) return error.MongrelKvGeometryMismatch;
        if (is_partial and slot.cache.entries[l.layer_id].offset != expected_layer_offset) {
            return error.MongrelKvGeometryMismatch;
        }
    }
    if (!is_partial and (staged.recurrent_layers.len > 0 or staged.qsa_indexers.len > 0 or staged.has_ple_conv or staged.ple_conv_f32.len > 0 or staged.tok_hist.len > 0)) {
        const ssm = slot.ssm_entries orelse return error.MongrelKvUnsupportedArchitecture;
        for (staged.recurrent_layers) |r| {
            if (r.layer_id >= ssm.len) return error.MongrelKvGeometryMismatch;
        }
        for (staged.qsa_indexers) |q| {
            if (q.layer_id >= ssm.len) return error.MongrelKvGeometryMismatch;
        }
        if ((staged.has_ple_conv or staged.ple_conv_f32.len > 0 or staged.tok_hist.len > 0) and staged.ple_layer_id >= ssm.len) {
            return error.MongrelKvGeometryMismatch;
        }
    }

    // Stage GPU tensors from bounded GPU hydrated cache or single batched upload BEFORE mutating slot.cache.
    const gpu_kv = try slot.allocator.alloc(StagedGpuKv, staged.kv_layers.len);
    defer {
        for (gpu_kv) |g| {
            if (g.k.ctx != null) _ = mlx.mlx_array_free(g.k);
            if (g.v.ctx != null) _ = mlx.mlx_array_free(g.v);
        }
        slot.allocator.free(gpu_kv);
    }
    for (gpu_kv) |*g| g.* = .{ .layer_id = 0 };

    const rec_count: usize = if (is_partial) 0 else staged.recurrent_layers.len;
    const gpu_rec = try slot.allocator.alloc(StagedGpuRec, rec_count);
    defer {
        for (gpu_rec) |g| {
            if (g.conv.ctx != null) _ = mlx.mlx_array_free(g.conv);
            if (g.state.ctx != null) _ = mlx.mlx_array_free(g.state);
        }
        slot.allocator.free(gpu_rec);
    }
    for (gpu_rec) |*g| g.* = .{ .layer_id = 0 };

    const qsa_count: usize = if (is_partial) 0 else staged.qsa_indexers.len;
    const gpu_qsa = try slot.allocator.alloc(StagedGpuQsa, qsa_count);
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

    const cache_key: GpuCacheKey = .{
        .model_ptr = @intFromPtr(xfm),
        .isolation_salt = staged.isolation_salt,
        .page_sha256 = staged.page_sha256,
        .page_crc32 = staged.page_crc32,
        .pos_offset = staged.pos_offset,
        .captured_token_origin = staged.captured_token_origin,
        .kv_dtype = kv_dtype,
        .ssm_dtype = ssm_dtype,
    };

    const gpu_cache_hit = try g_gpu_cache.lookupRetained(&cache_key, gpu_kv, gpu_rec, gpu_qsa, &gpu_ple);
    if (!gpu_cache_hit) {
        if (staged.metadata_only) {
            const miss_rkey = cache_key.toResidencyKey();
            mongrelkv_shared.hydratedRegistry().remove(&miss_rkey);
            mongrelkv_shared.admissionCache().invalidatePathMetaCache();
            return error.MongrelKvHydratedCacheEvicted;
        }
        const eval_vec = mlx.mlx_vector_array_new();
        if (eval_vec.ctx == null) return error.OutOfMemory;
        defer _ = mlx.mlx_vector_array_free(eval_vec);

        var total_gpu_bytes: usize = 0;
        const kv_elem_bytes = dtypeByteWidth(kv_dtype);
        const ssm_elem_bytes = dtypeByteWidth(ssm_dtype);

        for (staged.kv_layers, 0..) |l, i| {
            const sh = [_]c_int{ 1, @intCast(l.n_kv_heads), @intCast(l.n_tokens), @intCast(l.head_dim) };
            gpu_kv[i].layer_id = l.layer_id;
            gpu_kv[i].k = try hostBf16ToMlxDeferred(l.k_bhtd_bf16, &sh, kv_dtype, s);
            gpu_kv[i].v = try hostBf16ToMlxDeferred(l.v_bhtd_bf16, &sh, kv_dtype, s);
            try appendEvalHandle(eval_vec, gpu_kv[i].k);
            try appendEvalHandle(eval_vec, gpu_kv[i].v);
            total_gpu_bytes +|= 2 * l.k_bhtd_bf16.len * kv_elem_bytes;
        }
        for (0..rec_count) |i| {
            const r = staged.recurrent_layers[i];
            gpu_rec[i].layer_id = r.layer_id;
            if (r.conv_f32.len > 0) {
                const csh = [_]c_int{ 1, @intCast(r.conv_rows), @intCast(r.conv_dim) };
                gpu_rec[i].conv = try hostF32ToMlxDeferred(slot.allocator, r.conv_f32, &csh, kv_dtype, s);
                try appendEvalHandle(eval_vec, gpu_rec[i].conv);
                total_gpu_bytes +|= r.conv_f32.len * kv_elem_bytes;
            }
            if (r.state_f32.len > 0) {
                const ssh = [_]c_int{ 1, @intCast(r.state_d0), @intCast(r.state_d1), @intCast(r.state_d2) };
                gpu_rec[i].state = try hostF32ToMlxDeferred(slot.allocator, r.state_f32, &ssh, ssm_dtype, s);
                try appendEvalHandle(eval_vec, gpu_rec[i].state);
                total_gpu_bytes +|= r.state_f32.len * ssm_elem_bytes;
            }
        }
        for (0..qsa_count) |i| {
            const q = staged.qsa_indexers[i];
            gpu_qsa[i].layer_id = q.layer_id;
            gpu_qsa[i].pool_stride = @intCast(q.pool_stride);
            gpu_qsa[i].n_pool = @intCast(q.n_pool);
            if (q.ring_f32.len > 0 and q.idx_hd > 0 and staged.n_tokens > 0) {
                const lin = mongrelkv.page.linearizeCircularQsaRing(slot.allocator, q.ring_f32, q.idx_hd, staged.n_tokens, 32) catch return error.MongrelKvGeometryMismatch;
                defer if (lin.data.len > 0) slot.allocator.free(lin.data);
                if (lin.rows > 0) {
                    const rsh = [_]c_int{ 1, @intCast(lin.rows), @intCast(q.idx_hd) };
                    gpu_qsa[i].ring = try hostF32ToMlxDeferred(slot.allocator, lin.data, &rsh, kv_dtype, s);
                    try appendEvalHandle(eval_vec, gpu_qsa[i].ring);
                    total_gpu_bytes +|= lin.data.len * kv_elem_bytes;
                }
            }
            if (q.pooled_f32.len > 0 and q.idx_hd > 0) {
                const psh = [_]c_int{ 1, @intCast(q.n_pool), @intCast(q.idx_hd) };
                gpu_qsa[i].pooled = try hostF32ToMlxDeferred(slot.allocator, q.pooled_f32, &psh, kv_dtype, s);
                try appendEvalHandle(eval_vec, gpu_qsa[i].pooled);
                total_gpu_bytes +|= q.pooled_f32.len * kv_elem_bytes;
            }
        }
        if (!is_partial and staged.ple_conv_f32.len > 0 and staged.ple_conv_rows > 0 and staged.ple_conv_dim > 0) {
            const psh = [_]c_int{ 1, @intCast(staged.ple_conv_rows), @intCast(staged.ple_conv_dim) };
            gpu_ple = try hostF32ToMlxDeferred(slot.allocator, staged.ple_conv_f32, &psh, kv_dtype, s);
            try appendEvalHandle(eval_vec, gpu_ple);
            total_gpu_bytes +|= staged.ple_conv_f32.len * kv_elem_bytes;
        }

        // Single batched evaluation across ALL staged GPU tensors.
        if (mlx.mlx_vector_array_size(eval_vec) > 0) {
            try mlx.check(mlx.mlx_eval(eval_vec));
        }
        // Cache the full materialized GPU bundle before any partial slice mutation.
        g_gpu_cache.insertRetained(cache_key, gpu_kv, gpu_rec, gpu_qsa, gpu_ple, total_gpu_bytes);
    }

    if (is_partial) {
        try sliceGpuKvInPlace(gpu_kv, staged, plan.kv_slice_start, plan.kv_slice_len, s);
    }

    // Phase 2: Transactional commit into live slot KVCache + SSMCacheEntry.
    // Any mid-loop failure rolls back or scrubs every mutated KV layer before returning.
    var prefilled_prefix = false;
    var written_kv: usize = 0;
    var committed = false;
    errdefer if (!committed) {
        rollbackSlotHydration(slot, s, existing_prefix, prefilled_prefix, gpu_kv[0..written_kv]);
    };

    if (plan.prefix_prefill_end > plan.prefix_prefill_start) {
        prefilled_prefix = true;
        try prefillPrefixBeforeHydration(xfm, slot, slot.full_prompt[plan.prefix_prefill_start..plan.prefix_prefill_end]);
    }

    for (staged.kv_layers) |l| {
        if (slot.cache.entries[l.layer_id].offset != expected_layer_offset) {
            return error.MongrelKvGeometryMismatch;
        }
    }

    for (gpu_kv, 0..) |g, wi| {
        var view = try slot.cache.update(g.layer_id, g.k, g.v, s, 0);
        view.deinit();
        written_kv = wi + 1;
    }

    if (!is_partial and staged.format == .mkkv and staged.pos_offset > 0 and xfm.config.has_sliding_window and xfm.config.sliding_window > 0 and staged.n_tokens >= xfm.config.sliding_window) {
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
    if (!is_partial) if (slot.ssm_entries) |ssm| {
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
    };

    const hydrated_end: usize = plan.final_hydrated_end;
    slot.cache.step = hydrated_end;
    if (slot.ssm_entries != null) slot.moe_seq_offset = hydrated_end;
    committed = true;

    log.info(
        "[mongrelkv] hydrated {s}_v{d} tokens={d} slice={d}+{d} pos_offset={d} kv_layers={d} rec_layers={d} sparse_swa={} gpu_hit={}\n",
        .{
            @tagName(staged.format),
            staged.version,
            staged.n_tokens,
            plan.kv_slice_start,
            plan.kv_slice_len,
            staged.pos_offset,
            staged.kv_layers.len,
            rec_count,
            staged.sparse_swa_compacted,
            gpu_cache_hit,
        },
    );

    return if (staged.pos_offset > 0) slot.full_prompt[staged.pos_offset..] else slot.full_prompt;
}

/// Startup warmup of MLX MongrelKV hydration ops (BF16/FP32 upload, dtype cast to `actDtype()` /
/// `ssmStateDtype()`, 4D slice, and batched `mlx_eval`) so the first live MongrelKV request
/// avoids cold Metal/CUDA shader compilation latency.
pub fn warmupOps(xfm: *Transformer) void {
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    warmupOpsInner(xfm) catch |err| {
        log.warn("[mongrelkv] op warmup skipped ({s}); first hydration will compile kernels inline\n", .{@errorName(err)});
    };
}

fn warmupOpsInner(xfm: *Transformer) !void {
    const s = xfm.s;
    const kv_dtype = xfm.config.actDtype();
    const ssm_dtype = xfm.config.ssmStateDtype();
    const eval_vec = mlx.mlx_vector_array_new();
    if (eval_vec.ctx == null) return error.OutOfMemory;
    defer _ = mlx.mlx_vector_array_free(eval_vec);

    const bf16_zeros: [32]u16 = @splat(0);
    const f32_zeros: [32]f32 = @splat(0.0);
    const kv_sh = [_]c_int{ 1, 1, 1, 32 };
    const kv_arr = try hostBf16ToMlxDeferred(&bf16_zeros, &kv_sh, kv_dtype, s);
    defer _ = mlx.mlx_array_free(kv_arr);
    try appendEvalHandle(eval_vec, kv_arr);

    var sliced = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sliced);
    try mlx.check(mlx.mlx_slice(&sliced, kv_arr, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 1, 1, 32 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
    try appendEvalHandle(eval_vec, sliced);

    var f32_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32_cast);
    try mlx.check(mlx.mlx_astype(&f32_cast, kv_arr, .float32, s));
    var f32_contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32_contig);
    try mlx.check(mlx.mlx_contiguous(&f32_contig, f32_cast, false, s));
    try appendEvalHandle(eval_vec, f32_contig);

    var stack_buf: [256]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
    const ssm_arr = try hostF32ToMlxDeferred(fba.allocator(), &f32_zeros, &kv_sh, ssm_dtype, s);
    defer _ = mlx.mlx_array_free(ssm_arr);
    try appendEvalHandle(eval_vec, ssm_arr);

    try mlx.check(mlx.mlx_eval(eval_vec));
}

/// Prepare a lazy contiguous FP32 view of `arr` and append it to `eval_vec` for single batched evaluation.
fn prepareHostF32Deferred(
    arr: mlx.mlx_array,
    eval_vec: mlx.mlx_vector_array,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (arr.ctx == null) return error.MongrelKvGeometryMismatch;
    var f32_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32_arr);
    try mlx.check(mlx.mlx_astype(&f32_arr, arr, .float32, s));
    var contig = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, f32_arr, false, s));
    try appendEvalHandle(eval_vec, contig);
    return contig;
}

/// Copy an already-evaluated contiguous FP32 MLX array into an owned host slice, verifying finiteness.
fn copyEvaluatedF32Checked(allocator: std.mem.Allocator, contig: mlx.mlx_array) ![]f32 {
    if (contig.ctx == null) return error.MongrelKvGeometryMismatch;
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

/// Extract live global KV layers from a populated MLX slot into canonical `.mkkv` v1/v2 wire bytes
/// using a single batched `mlx_eval` across all layer tensors.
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

    const PendingKv = struct {
        layer_id: u16,
        head_dim: u16,
        k_arr: mlx.mlx_array,
        v_arr: mlx.mlx_array,
    };
    var pending: std.ArrayList(PendingKv) = .empty;
    defer {
        for (pending.items) |p| {
            _ = mlx.mlx_array_free(p.k_arr);
            _ = mlx.mlx_array_free(p.v_arr);
        }
        pending.deinit(allocator);
    }

    const eval_vec = mlx.mlx_vector_array_new();
    if (eval_vec.ctx == null) return error.OutOfMemory;
    defer _ = mlx.mlx_vector_array_free(eval_vec);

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
        const k_arr = try prepareHostF32Deferred(entry.key_view, eval_vec, s);
        errdefer _ = mlx.mlx_array_free(k_arr);
        const v_arr = try prepareHostF32Deferred(entry.value_view, eval_vec, s);
        errdefer _ = mlx.mlx_array_free(v_arr);
        try pending.append(allocator, .{
            .layer_id = @intCast(li),
            .head_dim = d,
            .k_arr = k_arr,
            .v_arr = v_arr,
        });
    }
    if (pending.items.len == 0) return error.MongrelKvGeometryMismatch;
    try mlx.check(mlx.mlx_eval(eval_vec));

    var layers: std.ArrayList(mongrelkv.MkkvExtractLayer) = .empty;
    defer {
        for (layers.items) |l| {
            allocator.free(l.k_bhtd);
            allocator.free(l.v_bhtd);
        }
        layers.deinit(allocator);
    }
    for (pending.items) |p| {
        const k_host = try copyEvaluatedF32Checked(allocator, p.k_arr);
        errdefer allocator.free(k_host);
        const v_host = try copyEvaluatedF32Checked(allocator, p.v_arr);
        errdefer allocator.free(v_host);
        try layers.append(allocator, .{
            .layer_id = p.layer_id,
            .head_dim = p.head_dim,
            .is_global = true,
            .quant = default_quant,
            .k_bhtd = k_host,
            .v_bhtd = v_host,
        });
    }
    if (version == 2 and last_layer_q8) {
        layers.items[layers.items.len - 1].quant = .int8_g32;
    }
    return mongrelkv.encodeMkkvFromBhtd(allocator, version, scope, default_quant, n_tokens, n_kv_heads, layers.items, strict_bolt_geometry);
}

/// Extract live Qwen4 hybrid slot state (QSA KV + indexer ring/pooled + GDN conv/state + PLE)
/// into canonical `MHSP` v1 (`fp32`) or v2 (`int8_g32` `rec8` / `bf16`) wire bytes using a
/// single batched `mlx_eval`.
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

    const PendingRec = struct { lid: u32, conv: mlx.mlx_array, state: mlx.mlx_array };
    const PendingKv = struct {
        lid: u32,
        head_dim: u32,
        k: mlx.mlx_array,
        v: mlx.mlx_array,
        ring: mlx.mlx_array = .{ .ctx = null },
        pooled: mlx.mlx_array = .{ .ctx = null },
        qsa_ratio: u32 = 0,
        qsa_pooled_blocks: u32 = 0,
    };

    var p_rec: std.ArrayList(PendingRec) = .empty;
    defer {
        for (p_rec.items) |p| {
            _ = mlx.mlx_array_free(p.conv);
            _ = mlx.mlx_array_free(p.state);
        }
        p_rec.deinit(allocator);
    }
    var p_kv: std.ArrayList(PendingKv) = .empty;
    defer {
        for (p_kv.items) |p| {
            _ = mlx.mlx_array_free(p.k);
            _ = mlx.mlx_array_free(p.v);
            if (p.ring.ctx != null) _ = mlx.mlx_array_free(p.ring);
            if (p.pooled.ctx != null) _ = mlx.mlx_array_free(p.pooled);
        }
        p_kv.deinit(allocator);
    }
    var p_ple: mlx.mlx_array = .{ .ctx = null };
    defer if (p_ple.ctx != null) {
        _ = mlx.mlx_array_free(p_ple);
    };

    const eval_vec = mlx.mlx_vector_array_new();
    if (eval_vec.ctx == null) return error.OutOfMemory;
    defer _ = mlx.mlx_vector_array_free(eval_vec);

    const ple_idx: u32 = if (xfm.config.ple_layer_idx >= 0) @intCast(xfm.config.ple_layer_idx) else 0;
    const ring_entries: usize = 64;
    const idx_hd: usize = @intCast(xfm.config.indexer_head_dim);

    for (0..n_layers) |li| {
        const lid: u32 = @intCast(li);
        if (xfm.config.isLinearLayer(lid)) {
            const e = &ssm[li];
            if (!e.initialized or e.conv_state.ctx == null or e.ssm_state.ctx == null) return error.MongrelKvGeometryMismatch;
            const conv = try prepareHostF32Deferred(e.conv_state, eval_vec, s);
            errdefer _ = mlx.mlx_array_free(conv);
            const state = try prepareHostF32Deferred(e.ssm_state, eval_vec, s);
            errdefer _ = mlx.mlx_array_free(state);
            try p_rec.append(allocator, .{ .lid = lid, .conv = conv, .state = state });
            if (xfm.config.ple_layer_idx >= 0 and lid == ple_idx and e.aux_state.ctx != null) {
                p_ple = try prepareHostF32Deferred(e.aux_state, eval_vec, s);
            }
        } else {
            const ce = &slot.cache.entries[li];
            if (!ce.initialized or ce.key_view.ctx == null or ce.value_view.ctx == null) return error.MongrelKvGeometryMismatch;
            const k_arr = try prepareHostF32Deferred(ce.key_view, eval_vec, s);
            errdefer _ = mlx.mlx_array_free(k_arr);
            const v_arr = try prepareHostF32Deferred(ce.value_view, eval_vec, s);
            errdefer _ = mlx.mlx_array_free(v_arr);
            var item: PendingKv = .{ .lid = lid, .head_dim = xfm.config.layerHeadDim(lid), .k = k_arr, .v = v_arr };
            errdefer {
                if (item.ring.ctx != null) _ = mlx.mlx_array_free(item.ring);
                if (item.pooled.ctx != null) _ = mlx.mlx_array_free(item.pooled);
            }
            const e = &ssm[li];
            if (idx_hd > 0 and e.aux_state.ctx != null) {
                item.ring = try prepareHostF32Deferred(e.aux_state, eval_vec, s);
                if (e.qsa_pooled.ctx != null) {
                    item.pooled = try prepareHostF32Deferred(e.qsa_pooled, eval_vec, s);
                }
                item.qsa_ratio = @intCast(e.qsa_ratio);
                item.qsa_pooled_blocks = @intCast(e.qsa_pooled_blocks);
            }
            try p_kv.append(allocator, item);
        }
    }

    if (mlx.mlx_vector_array_size(eval_vec) > 0) {
        try mlx.check(mlx.mlx_eval(eval_vec));
    }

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

    for (p_rec.items) |p| {
        const conv = try copyEvaluatedF32Checked(allocator, p.conv);
        errdefer allocator.free(conv);
        const state = try copyEvaluatedF32Checked(allocator, p.state);
        errdefer allocator.free(state);
        try rec_list.append(allocator, .{
            .layer_id = p.lid,
            .conv_rows = xfm.config.linear_conv_kernel_dim -| 1,
            .conv_dim = 2 * xfm.config.linear_num_key_heads * xfm.config.linear_key_head_dim + xfm.config.linear_num_value_heads * xfm.config.linear_value_head_dim,
            .conv_f32 = conv,
            .state_d0 = xfm.config.linear_num_value_heads,
            .state_d1 = xfm.config.linear_value_head_dim,
            .state_d2 = xfm.config.linear_key_head_dim,
            .state_f32 = state,
        });
    }
    for (p_kv.items) |p| {
        const k_host = try copyEvaluatedF32Checked(allocator, p.k);
        errdefer allocator.free(k_host);
        const v_host = try copyEvaluatedF32Checked(allocator, p.v);
        errdefer allocator.free(v_host);
        try kv_list.append(allocator, .{
            .layer_id = p.lid,
            .is_global = true,
            .n_kv_heads = xfm.config.num_key_value_heads,
            .n_tokens = meta.n_pos,
            .head_dim = p.head_dim,
            .k_bhtd = k_host,
            .v_bhtd = v_host,
        });
        if (p.ring.ctx != null) {
            const raw_lin = try copyEvaluatedF32Checked(allocator, p.ring);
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
            const pooled: []f32 = if (p.pooled.ctx != null) try copyEvaluatedF32Checked(allocator, p.pooled) else &.{};
            errdefer if (pooled.len > 0) allocator.free(pooled);
            try idx_list.append(allocator, .{
                .layer_id = p.lid,
                .idx_hd = @intCast(idx_hd),
                .pool_stride = p.qsa_ratio,
                .n_pool = p.qsa_pooled_blocks,
                .ring_f32 = ring,
                .pooled_f32 = pooled,
            });
        }
    }

    const ple_conv_f32: []f32 = if (p_ple.ctx != null) try copyEvaluatedF32Checked(allocator, p_ple) else &.{};
    defer if (ple_conv_f32.len > 0) allocator.free(ple_conv_f32);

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
        .kv_type = @backingInt(meta.kv_type),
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
/// into canonical `CHSP` v1 (`fp32`) or v2 (`int8_g32` `rec8` / `bf16`) wire bytes using a
/// single batched `mlx_eval`.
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

    const PendingRec = struct { lid: u32, conv: mlx.mlx_array, state: mlx.mlx_array };
    const PendingKv = struct { lid: u32, k: mlx.mlx_array, v: mlx.mlx_array };

    var p_rec: std.ArrayList(PendingRec) = .empty;
    defer {
        for (p_rec.items) |p| {
            _ = mlx.mlx_array_free(p.conv);
            _ = mlx.mlx_array_free(p.state);
        }
        p_rec.deinit(allocator);
    }
    var p_kv: std.ArrayList(PendingKv) = .empty;
    defer {
        for (p_kv.items) |p| {
            _ = mlx.mlx_array_free(p.k);
            _ = mlx.mlx_array_free(p.v);
        }
        p_kv.deinit(allocator);
    }
    var pattern = try allocator.alloc(u8, n_layers);
    defer allocator.free(pattern);

    const eval_vec = mlx.mlx_vector_array_new();
    if (eval_vec.ctx == null) return error.OutOfMemory;
    defer _ = mlx.mlx_vector_array_free(eval_vec);

    const ssm_inner: u32 = xfm.config.mamba_num_heads * xfm.config.mamba_head_dim;
    const conv_dim: u32 = ssm_inner + 2 * xfm.config.mamba_n_groups * xfm.config.ssm_state_size;

    for (0..n_layers) |li| {
        switch (xfm.config.layer_block_types[li]) {
            .mamba2 => {
                pattern[li] = 'M';
                const e = &ssm[li];
                if (!e.initialized or e.conv_state.ctx == null or e.ssm_state.ctx == null) return error.MongrelKvGeometryMismatch;
                const conv = try prepareHostF32Deferred(e.conv_state, eval_vec, s);
                errdefer _ = mlx.mlx_array_free(conv);
                const state = try prepareHostF32Deferred(e.ssm_state, eval_vec, s);
                errdefer _ = mlx.mlx_array_free(state);
                try p_rec.append(allocator, .{ .lid = @intCast(li), .conv = conv, .state = state });
            },
            .attention => {
                pattern[li] = '*';
                const ce = &slot.cache.entries[li];
                if (!ce.initialized or ce.key_view.ctx == null or ce.value_view.ctx == null) return error.MongrelKvGeometryMismatch;
                const k_arr = try prepareHostF32Deferred(ce.key_view, eval_vec, s);
                errdefer _ = mlx.mlx_array_free(k_arr);
                const v_arr = try prepareHostF32Deferred(ce.value_view, eval_vec, s);
                errdefer _ = mlx.mlx_array_free(v_arr);
                try p_kv.append(allocator, .{ .lid = @intCast(li), .k = k_arr, .v = v_arr });
            },
            else => {
                pattern[li] = 'E';
            },
        }
    }

    if (mlx.mlx_vector_array_size(eval_vec) > 0) {
        try mlx.check(mlx.mlx_eval(eval_vec));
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

    for (p_rec.items) |p| {
        const conv = try copyEvaluatedF32Checked(allocator, p.conv);
        errdefer allocator.free(conv);
        const state = try copyEvaluatedF32Checked(allocator, p.state);
        errdefer allocator.free(state);
        try rec_list.append(allocator, .{
            .layer_id = p.lid,
            .conv_rows = xfm.config.mamba_conv_kernel -| 1,
            .conv_dim = conv_dim,
            .conv_f32 = conv,
            .state_d0 = xfm.config.mamba_num_heads,
            .state_d1 = xfm.config.mamba_head_dim,
            .state_d2 = xfm.config.ssm_state_size,
            .state_f32 = state,
        });
    }
    for (p_kv.items) |p| {
        const k_host = try copyEvaluatedF32Checked(allocator, p.k);
        errdefer allocator.free(k_host);
        const v_host = try copyEvaluatedF32Checked(allocator, p.v);
        errdefer allocator.free(v_host);
        try kv_list.append(allocator, .{
            .layer_id = p.lid,
            .is_global = true,
            .n_kv_heads = xfm.config.num_key_value_heads,
            .n_tokens = meta.n_pos,
            .head_dim = xfm.config.head_dim,
            .k_bhtd = k_host,
            .v_bhtd = v_host,
        });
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
        .kv_type = @backingInt(meta.kv_type),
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
