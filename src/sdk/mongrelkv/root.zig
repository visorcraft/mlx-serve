//! MongrelKV SDK module for mlx-serve: fail-closed security (`spec/SECURITY.md`),
//! `MKKV` v1/v2 sparse global-only KV decoding + FP64 RoPE rebasing, `MHSP` v1/v2
//! (Qwen4) and `CHSP` v1/v2 (Cascade 3 / Nemotron-H) hybrid state staging, and
//! portable CPU reference hydration for hermetic sparse-SWA and hybrid verification.

const std = @import("std");

pub const security = @import("security.zig");
pub const page = @import("page.zig");
pub const request = @import("request.zig");

pub const DEFAULT_GPU_HYDRATED_CACHE_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;
pub const DEFAULT_GPU_HYDRATED_CACHE_MAX_ENTRIES: usize = 16;

pub const Policy = security.Policy;
pub const VerifiedPage = security.VerifiedPage;
pub const SecurityError = security.SecurityError;
pub const BaseFingerprint = security.BaseFingerprint;
pub const ModelBaseFingerprint = security.ModelBaseFingerprint;
pub const ManifestInfo = security.ManifestInfo;
pub const ByteCeilingKind = security.ByteCeilingKind;
pub const BlobCeilingSource = security.BlobCeilingSource;
pub const ByteCeilingExceeded = security.ByteCeilingExceeded;
pub const FileStatIdentity = security.FileStatIdentity;
pub const BundleStatIdentity = security.BundleStatIdentity;
pub const ConfinedBundleRaw = security.ConfinedBundleRaw;

pub const PageFormat = page.PageFormat;
pub const RopeStyle = page.RopeStyle;
pub const LayerSpec = page.LayerSpec;
pub const ArchFamily = page.ArchFamily;
pub const ModelGeometry = page.ModelGeometry;
pub const Capabilities = page.Capabilities;
pub const describeCapabilities = page.describeCapabilities;
pub const HydrateError = page.HydrateError;
pub const SlicePlan = page.SlicePlan;
pub const StagedKvLayer = page.StagedKvLayer;
pub const StagedQsaIndexer = page.StagedQsaIndexer;
pub const StagedRecurrentLayer = page.StagedRecurrentLayer;
pub const StagedHydration = page.StagedHydration;
pub const StageOptions = page.StageOptions;
pub const MkkvQuantKind = page.MkkvQuantKind;
pub const MkkvExtractLayer = page.MkkvExtractLayer;
pub const HybridRecurrentQuant = page.HybridRecurrentQuant;
pub const HybridKvType = page.HybridKvType;
pub const HybridEnvelopeMeta = page.HybridEnvelopeMeta;
pub const MhspExtractInput = page.MhspExtractInput;
pub const ChspExtractInput = page.ChspExtractInput;
pub const bf16IsFinite = page.bf16IsFinite;
pub const bf16ToF32 = page.bf16ToF32;
pub const f32ToBf16RneFinite = page.f32ToBf16RneFinite;
pub const f32SliceToBf16Checked = page.f32SliceToBf16Checked;
pub const encodeMkkvFromBhtd = page.encodeMkkvFromBhtd;
pub const encodeMhspFromHost = page.encodeMhspFromHost;
pub const encodeChspFromHost = page.encodeChspFromHost;
pub const inspectMhspFullDecodedBytes = page.inspectMhspFullDecodedBytes;
pub const inspectChspFullDecodedBytes = page.inspectChspFullDecodedBytes;
pub const LaunchConfig = request.LaunchConfig;
pub const Rejection = request.Rejection;
pub const PreparedRequest = request.PreparedRequest;
pub const HydratedResidencyKey = request.HydratedResidencyKey;
pub const HydratedResidencyLease = request.HydratedResidencyLease;
pub const HydratedResidencyRegistry = request.HydratedResidencyRegistry;
pub const HydratedProbeTarget = request.HydratedProbeTarget;
pub const HydratedResidencyProbe = request.HydratedResidencyProbe;
pub const VerifiedPageSummary = request.VerifiedPageSummary;
pub const PageAdmissionCache = request.PageAdmissionCache;
pub const AdmissionCacheStats = request.AdmissionCacheStats;
pub const buildSaltedPrefixKey = request.buildSaltedPrefixKey;
pub const invalidateBaseFingerprintCache = request.invalidateBaseFingerprintCache;
pub const clearBaseFingerprintCache = request.clearBaseFingerprintCache;

/// Portable CPU reference KV cache mirroring `KVCache` semantics for hermetic
/// verification of sparse global-only SWA compaction, RoPE rebasing, and
/// two-phase atomic injection.
pub const CpuKvLayer = struct {
    initialized: bool = false,
    is_global: bool = true,
    n_kv_heads: u32 = 0,
    head_dim: u32 = 0,
    offset: u32 = 0,
    k_bhtd: std.ArrayList(f32) = .empty,
    v_bhtd: std.ArrayList(f32) = .empty,

    pub fn deinit(self: *CpuKvLayer, allocator: std.mem.Allocator) void {
        self.k_bhtd.deinit(allocator);
        self.v_bhtd.deinit(allocator);
    }

    pub fn appendBhtd(
        self: *CpuKvLayer,
        allocator: std.mem.Allocator,
        n_kv_heads: u32,
        n_tokens: u32,
        head_dim: u32,
        k_new: []const f32,
        v_new: []const f32,
    ) !void {
        const expected = @as(usize, n_kv_heads) * @as(usize, n_tokens) * @as(usize, head_dim);
        if (k_new.len != expected or v_new.len != expected) return error.GeometryMismatch;
        if (!self.initialized) {
            try self.k_bhtd.appendSlice(allocator, k_new);
            try self.v_bhtd.appendSlice(allocator, v_new);
            self.n_kv_heads = n_kv_heads;
            self.head_dim = head_dim;
            self.offset = n_tokens;
            self.initialized = true;
            return;
        }
        if (self.n_kv_heads != n_kv_heads or self.head_dim != head_dim) return error.GeometryMismatch;
        const old_t: usize = self.offset;
        const new_t: usize = old_t + n_tokens;
        const total = @as(usize, n_kv_heads) * new_t * @as(usize, head_dim);
        var next_k = try std.ArrayList(f32).initCapacity(allocator, total);
        errdefer next_k.deinit(allocator);
        var next_v = try std.ArrayList(f32).initCapacity(allocator, total);
        errdefer next_v.deinit(allocator);
        next_k.items.len = total;
        next_v.items.len = total;
        for (0..n_kv_heads) |h| {
            const old_off = h * old_t * head_dim;
            const add_off = h * n_tokens * head_dim;
            const dst_off = h * new_t * head_dim;
            const old_span = old_t * head_dim;
            const add_span = @as(usize, n_tokens) * head_dim;
            @memcpy(next_k.items[dst_off .. dst_off + old_span], self.k_bhtd.items[old_off .. old_off + old_span]);
            @memcpy(next_k.items[dst_off + old_span .. dst_off + old_span + add_span], k_new[add_off .. add_off + add_span]);
            @memcpy(next_v.items[dst_off .. dst_off + old_span], self.v_bhtd.items[old_off .. old_off + old_span]);
            @memcpy(next_v.items[dst_off + old_span .. dst_off + old_span + add_span], v_new[add_off .. add_off + add_span]);
        }
        self.k_bhtd.deinit(allocator);
        self.v_bhtd.deinit(allocator);
        self.k_bhtd = next_k;
        self.v_bhtd = next_v;
        self.offset = @intCast(new_t);
    }
    pub fn truncate(self: *CpuKvLayer, allocator: std.mem.Allocator, new_offset: u32) void {
        if (!self.initialized or new_offset >= self.offset) return;
        if (new_offset == 0) {
            self.k_bhtd.clearRetainingCapacity();
            self.v_bhtd.clearRetainingCapacity();
            self.offset = 0;
            self.n_kv_heads = 0;
            self.head_dim = 0;
            self.initialized = false;
            return;
        }
        const old_t: usize = self.offset;
        const new_t: usize = new_offset;
        const hd: usize = self.head_dim;
        const nh: usize = self.n_kv_heads;
        // Compact in-place (dst_off <= old_off for every head h).
        for (0..nh) |h| {
            const old_off = h * old_t * hd;
            const dst_off = h * new_t * hd;
            const keep_span = new_t * hd;
            if (dst_off != old_off) {
                std.mem.copyForwards(f32, self.k_bhtd.items[dst_off .. dst_off + keep_span], self.k_bhtd.items[old_off .. old_off + keep_span]);
                std.mem.copyForwards(f32, self.v_bhtd.items[dst_off .. dst_off + keep_span], self.v_bhtd.items[old_off .. old_off + keep_span]);
            }
        }
        self.k_bhtd.items.len = nh * new_t * hd;
        self.v_bhtd.items.len = nh * new_t * hd;
        self.offset = new_offset;
        _ = allocator;
    }
};

pub const CpuRecurrentLayer = struct {
    initialized: bool = false,
    conv_f32: []f32 = &.{},
    state_f32: []f32 = &.{},
    qsa_ring_f32: []f32 = &.{},
    qsa_pooled_f32: []f32 = &.{},
    qsa_hist_rows: u32 = 0,
    ple_conv_f32: []f32 = &.{},

    pub fn deinit(self: *CpuRecurrentLayer, allocator: std.mem.Allocator) void {
        if (self.conv_f32.len > 0) allocator.free(self.conv_f32);
        if (self.state_f32.len > 0) allocator.free(self.state_f32);
        if (self.qsa_ring_f32.len > 0) allocator.free(self.qsa_ring_f32);
        if (self.qsa_pooled_f32.len > 0) allocator.free(self.qsa_pooled_f32);
        if (self.ple_conv_f32.len > 0) allocator.free(self.ple_conv_f32);
        self.* = .{};
    }
};

fn extractStagedLayerSliceF32(
    allocator: std.mem.Allocator,
    l: *const StagedKvLayer,
    slice_start: u32,
    slice_len: u32,
) !struct { k: []f32, v: []f32 } {
    if (slice_start > l.n_tokens or slice_len > l.n_tokens - slice_start) return error.GeometryMismatch;
    const nh: usize = l.n_kv_heads;
    const tot_t: usize = l.n_tokens;
    const hd: usize = l.head_dim;
    const sl_t: usize = slice_len;
    const out_elems = nh * sl_t * hd;
    const k_out = try allocator.alloc(f32, out_elems);
    errdefer allocator.free(k_out);
    const v_out = try allocator.alloc(f32, out_elems);
    errdefer allocator.free(v_out);

    const has_f32 = l.k_bhtd.len > 0 and l.v_bhtd.len > 0;
    const has_bf16 = l.k_bhtd_bf16.len > 0 and l.v_bhtd_bf16.len > 0;
    if (!has_f32 and !has_bf16) return error.GeometryMismatch;

    for (0..nh) |h| {
        const src_base = (h * tot_t + @as(usize, slice_start)) * hd;
        const dst_base = h * sl_t * hd;
        const span = sl_t * hd;
        if (has_f32) {
            @memcpy(k_out[dst_base .. dst_base + span], l.k_bhtd[src_base .. src_base + span]);
            @memcpy(v_out[dst_base .. dst_base + span], l.v_bhtd[src_base .. src_base + span]);
        } else {
            for (0..span) |idx| {
                k_out[dst_base + idx] = page.bf16ToF32(l.k_bhtd_bf16[src_base + idx]);
                v_out[dst_base + idx] = page.bf16ToF32(l.v_bhtd_bf16[src_base + idx]);
            }
        }
    }
    return .{ .k = k_out, .v = v_out };
}

pub const CpuReferenceCache = struct {
    allocator: std.mem.Allocator,
    layers: []CpuKvLayer,
    recurrent: []CpuRecurrentLayer,
    step: u32 = 0,
    /// Optional fault-injection index for transactional rollback verification: when set,
    /// `hydrateAtomic` / `hydrateSliceAtomic` fails on the specified KV layer index mid-commit.
    fail_kv_layer_index: ?usize = null,

    pub fn init(allocator: std.mem.Allocator, n_layers: u32) !CpuReferenceCache {
        const layers = try allocator.alloc(CpuKvLayer, n_layers);
        errdefer allocator.free(layers);
        for (layers) |*l| l.* = .{};
        const recurrent = try allocator.alloc(CpuRecurrentLayer, n_layers);
        errdefer allocator.free(recurrent);
        for (recurrent) |*r| r.* = .{};
        return .{ .allocator = allocator, .layers = layers, .recurrent = recurrent };
    }

    pub fn deinit(self: *CpuReferenceCache) void {
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        for (self.recurrent) |*r| r.deinit(self.allocator);
        self.allocator.free(self.recurrent);
    }

    /// Two-phase atomic hydration into `CpuReferenceCache` with worker-side TOCTOU re-verification
    /// and transactional rollback on any mid-loop layer update failure.
    pub fn hydrateAtomic(
        self: *CpuReferenceCache,
        staged: *const StagedHydration,
        pinned_sha256: []const u8,
        pinned_crc32: u32,
    ) !void {
        if (staged.pos_offset != self.step) return error.GeometryMismatch;
        _ = try self.hydrateSliceAtomic(staged, pinned_sha256, pinned_crc32);
    }

    /// Two-phase atomic hydration supporting full injection, pure-GQA partial-overlap slice-injection
    /// (`pos_offset < self.step < pos_offset + n_tokens`, preserving exact RoPE `delta_pos`), and
    /// full-coverage no-op (`self.step >= pos_offset + n_tokens`). Rolls back every mutated KV layer
    /// and `self.step` if any mid-loop layer update fails. Returns the number of tokens appended.
    pub fn hydrateSliceAtomic(
        self: *CpuReferenceCache,
        staged: *const StagedHydration,
        pinned_sha256: []const u8,
        pinned_crc32: u32,
    ) !u32 {
        // Phase 1: Re-verify integrity & bounds BEFORE mutating any layer.
        try staged.verifyStagedIntegrity(pinned_sha256, pinned_crc32);
        if (staged.metadata_only) return error.ToctouMismatch;
        const plan = try staged.slicePlan(self.step);
        switch (plan.kind) {
            .already_covered => return 0,
            .full => {
                if (plan.prefix_prefill_start != plan.prefix_prefill_end) return error.GeometryMismatch;
                return try self.commitRangeAtomic(staged, 0, staged.n_tokens, true);
            },
            .partial_slice => {
                return try self.commitRangeAtomic(staged, plan.kv_slice_start, plan.kv_slice_len, false);
            },
        }
    }

    fn commitRangeAtomic(
        self: *CpuReferenceCache,
        staged: *const StagedHydration,
        slice_start: u32,
        slice_len: u32,
        include_recurrent: bool,
    ) !u32 {
        const expected_offset: u32 = self.step;
        for (staged.kv_layers) |l| {
            if (l.layer_id >= self.layers.len) return error.GeometryMismatch;
            if (self.layers[l.layer_id].offset != expected_offset) return error.GeometryMismatch;
        }
        if (include_recurrent) {
            for (staged.recurrent_layers) |r| {
                if (r.layer_id >= self.recurrent.len) return error.GeometryMismatch;
                if (self.recurrent[r.layer_id].initialized) return error.GeometryMismatch;
            }
            for (staged.qsa_indexers) |q| {
                if (q.layer_id >= self.recurrent.len) return error.GeometryMismatch;
            }
            if (staged.ple_conv_f32.len > 0 and staged.ple_layer_id >= self.recurrent.len) {
                return error.GeometryMismatch;
            }
        }

        // Pre-widen all KV slices before mutating live cache.
        const kv_k_slices = try self.allocator.alloc([]f32, staged.kv_layers.len);
        defer self.allocator.free(kv_k_slices);
        const kv_v_slices = try self.allocator.alloc([]f32, staged.kv_layers.len);
        defer self.allocator.free(kv_v_slices);
        var kv_built: usize = 0;
        defer {
            for (0..kv_built) |i| {
                self.allocator.free(kv_k_slices[i]);
                self.allocator.free(kv_v_slices[i]);
            }
        }
        for (staged.kv_layers, 0..) |*l, i| {
            const pair = try extractStagedLayerSliceF32(self.allocator, l, slice_start, slice_len);
            kv_k_slices[i] = pair.k;
            kv_v_slices[i] = pair.v;
            kv_built = i + 1;
        }

        // Pre-allocate all recurrent copies before mutating live cache (atomic rollback on OOM).
        const rec_count: usize = if (include_recurrent) staged.recurrent_layers.len else 0;
        const rec_convs = try self.allocator.alloc([]f32, rec_count);
        defer self.allocator.free(rec_convs);
        const rec_states = try self.allocator.alloc([]f32, rec_count);
        defer self.allocator.free(rec_states);
        var rec_built: usize = 0;
        errdefer {
            for (0..rec_built) |i| {
                if (rec_convs[i].len > 0) self.allocator.free(rec_convs[i]);
                if (rec_states[i].len > 0) self.allocator.free(rec_states[i]);
            }
        }
        for (0..rec_count) |i| {
            const r = staged.recurrent_layers[i];
            rec_convs[i] = if (r.conv_f32.len > 0) try self.allocator.dupe(f32, r.conv_f32) else &.{};
            errdefer if (rec_convs[i].len > 0) self.allocator.free(rec_convs[i]);
            rec_states[i] = if (r.state_f32.len > 0) try self.allocator.dupe(f32, r.state_f32) else &.{};
            rec_built = i + 1;
        }

        const idx_count: usize = if (include_recurrent) staged.qsa_indexers.len else 0;
        const idx_rings = try self.allocator.alloc([]f32, idx_count);
        defer self.allocator.free(idx_rings);
        const idx_pools = try self.allocator.alloc([]f32, idx_count);
        defer self.allocator.free(idx_pools);
        var idx_built: usize = 0;
        errdefer {
            for (0..idx_built) |i| {
                if (idx_rings[i].len > 0) self.allocator.free(idx_rings[i]);
                if (idx_pools[i].len > 0) self.allocator.free(idx_pools[i]);
            }
        }
        for (0..idx_count) |i| {
            const q = staged.qsa_indexers[i];
            idx_rings[i] = if (q.ring_f32.len > 0) try self.allocator.dupe(f32, q.ring_f32) else &.{};
            errdefer if (idx_rings[i].len > 0) self.allocator.free(idx_rings[i]);
            idx_pools[i] = if (q.pooled_f32.len > 0) try self.allocator.dupe(f32, q.pooled_f32) else &.{};
            idx_built = i + 1;
        }

        const ple_copy: []f32 = if (include_recurrent and staged.ple_conv_f32.len > 0)
            try self.allocator.dupe(f32, staged.ple_conv_f32)
        else
            &.{};
        errdefer if (ple_copy.len > 0) self.allocator.free(ple_copy);

        // Phase 2: Transactional commit into live cache. Omitted SWA layers stay strictly untouched.
        // If any layer append fails mid-loop, roll back all earlier layers to `expected_offset`.
        const prev_step = self.step;
        var written_kv: usize = 0;
        var committed = false;
        errdefer if (!committed) {
            for (0..written_kv) |wi| {
                self.layers[staged.kv_layers[wi].layer_id].truncate(self.allocator, expected_offset);
            }
            self.step = prev_step;
        };

        for (staged.kv_layers, 0..) |l, i| {
            if (self.fail_kv_layer_index) |fi| {
                if (fi == i) return error.OutOfMemory;
            }
            try self.layers[l.layer_id].appendBhtd(self.allocator, l.n_kv_heads, slice_len, l.head_dim, kv_k_slices[i], kv_v_slices[i]);
            self.layers[l.layer_id].is_global = l.is_global;
            written_kv = i + 1;
        }
        if (include_recurrent) {
            for (staged.recurrent_layers, 0..) |r, i| {
                self.recurrent[r.layer_id].conv_f32 = rec_convs[i];
                self.recurrent[r.layer_id].state_f32 = rec_states[i];
                self.recurrent[r.layer_id].initialized = true;
            }
            for (staged.qsa_indexers, 0..) |q, i| {
                self.recurrent[q.layer_id].qsa_ring_f32 = idx_rings[i];
                self.recurrent[q.layer_id].qsa_pooled_f32 = idx_pools[i];
                self.recurrent[q.layer_id].qsa_hist_rows = staged.n_tokens;
                self.recurrent[q.layer_id].initialized = true;
            }
            if (ple_copy.len > 0) {
                self.recurrent[staged.ple_layer_id].ple_conv_f32 = ple_copy;
                self.recurrent[staged.ple_layer_id].initialized = true;
            }
        }
        self.step = expected_offset + slice_len;
        committed = true;
        return slice_len;
    }

    /// Extract all populated global layers of `CpuReferenceCache` into canonical `.mkkv` v1/v2 bytes.
    pub fn extractMkkv(
        self: *const CpuReferenceCache,
        allocator: std.mem.Allocator,
        version: u16,
        scope: @import("mongrelkv_c").mk_mkkv_scope_t,
        default_quant: MkkvQuantKind,
        last_layer_q8: bool,
        strict_bolt_geometry: bool,
    ) ![]u8 {
        var list: std.ArrayList(MkkvExtractLayer) = .empty;
        defer list.deinit(allocator);
        var n_tokens: u32 = 0;
        var n_kv_heads: u16 = 0;
        for (self.layers, 0..) |l, li| {
            if (!l.initialized) continue;
            if (n_tokens == 0) {
                n_tokens = l.offset;
                n_kv_heads = @intCast(l.n_kv_heads);
            } else if (l.offset != n_tokens or l.n_kv_heads != n_kv_heads) {
                return error.GeometryMismatch;
            }
            try list.append(allocator, .{
                .layer_id = @intCast(li),
                .head_dim = @intCast(l.head_dim),
                .is_global = l.is_global,
                .quant = default_quant,
                .k_bhtd = l.k_bhtd.items,
                .v_bhtd = l.v_bhtd.items,
            });
        }
        if (list.items.len == 0) return error.GeometryMismatch;
        if (version == 2 and last_layer_q8) {
            list.items[list.items.len - 1].quant = .int8_g32;
        }
        return encodeMkkvFromBhtd(allocator, version, scope, default_quant, n_tokens, n_kv_heads, list.items, strict_bolt_geometry);
    }
};
