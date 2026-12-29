//! MongrelKV SDK module for mlx-serve: fail-closed security (`spec/SECURITY.md`),
//! `MKKV` v1/v2 sparse global-only KV decoding + FP64 RoPE rebasing, `MHSP` v1/v2
//! (Qwen4) and `CHSP` v1/v2 (Cascade 3 / Nemotron-H) hybrid state staging, and
//! portable CPU reference hydration for hermetic sparse-SWA and hybrid verification.

const std = @import("std");

pub const security = @import("security.zig");
pub const page = @import("page.zig");
pub const request = @import("request.zig");

pub const Policy = security.Policy;
pub const VerifiedPage = security.VerifiedPage;
pub const SecurityError = security.SecurityError;
pub const BaseFingerprint = security.BaseFingerprint;
pub const ManifestInfo = security.ManifestInfo;

pub const PageFormat = page.PageFormat;
pub const RopeStyle = page.RopeStyle;
pub const LayerSpec = page.LayerSpec;
pub const ArchFamily = page.ArchFamily;
pub const ModelGeometry = page.ModelGeometry;
pub const Capabilities = page.Capabilities;
pub const describeCapabilities = page.describeCapabilities;
pub const HydrateError = page.HydrateError;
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
pub const encodeMkkvFromBhtd = page.encodeMkkvFromBhtd;
pub const encodeMhspFromHost = page.encodeMhspFromHost;
pub const encodeChspFromHost = page.encodeChspFromHost;
pub const LaunchConfig = request.LaunchConfig;
pub const Rejection = request.Rejection;
pub const PreparedRequest = request.PreparedRequest;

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

pub const CpuReferenceCache = struct {
    allocator: std.mem.Allocator,
    layers: []CpuKvLayer,
    recurrent: []CpuRecurrentLayer,
    step: u32 = 0,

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

    /// Two-phase atomic hydration into `CpuReferenceCache` with worker-side TOCTOU re-verification.
    pub fn hydrateAtomic(
        self: *CpuReferenceCache,
        staged: *const StagedHydration,
        pinned_sha256: []const u8,
        pinned_crc32: u32,
    ) !void {
        // Phase 1: Re-verify integrity & bounds BEFORE mutating any layer.
        try staged.verifyStagedIntegrity(pinned_sha256, pinned_crc32);
        if (staged.pos_offset != self.step) return error.GeometryMismatch;
        for (staged.kv_layers) |l| {
            if (l.layer_id >= self.layers.len) return error.GeometryMismatch;
            if (self.layers[l.layer_id].offset != staged.pos_offset) return error.GeometryMismatch;
        }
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

        // Pre-allocate all recurrent copies before mutating live cache (atomic rollback on OOM).
        var rec_convs = try self.allocator.alloc([]f32, staged.recurrent_layers.len);
        defer self.allocator.free(rec_convs);
        var rec_states = try self.allocator.alloc([]f32, staged.recurrent_layers.len);
        defer self.allocator.free(rec_states);
        var rec_built: usize = 0;
        errdefer {
            for (0..rec_built) |i| {
                if (rec_convs[i].len > 0) self.allocator.free(rec_convs[i]);
                if (rec_states[i].len > 0) self.allocator.free(rec_states[i]);
            }
        }
        for (staged.recurrent_layers, 0..) |r, i| {
            rec_convs[i] = if (r.conv_f32.len > 0) try self.allocator.dupe(f32, r.conv_f32) else &.{};
            errdefer if (rec_convs[i].len > 0) self.allocator.free(rec_convs[i]);
            rec_states[i] = if (r.state_f32.len > 0) try self.allocator.dupe(f32, r.state_f32) else &.{};
            rec_built = i + 1;
        }

        var idx_rings = try self.allocator.alloc([]f32, staged.qsa_indexers.len);
        defer self.allocator.free(idx_rings);
        var idx_pools = try self.allocator.alloc([]f32, staged.qsa_indexers.len);
        defer self.allocator.free(idx_pools);
        var idx_built: usize = 0;
        errdefer {
            for (0..idx_built) |i| {
                if (idx_rings[i].len > 0) self.allocator.free(idx_rings[i]);
                if (idx_pools[i].len > 0) self.allocator.free(idx_pools[i]);
            }
        }
        for (staged.qsa_indexers, 0..) |q, i| {
            idx_rings[i] = if (q.ring_f32.len > 0) try self.allocator.dupe(f32, q.ring_f32) else &.{};
            errdefer if (idx_rings[i].len > 0) self.allocator.free(idx_rings[i]);
            idx_pools[i] = if (q.pooled_f32.len > 0) try self.allocator.dupe(f32, q.pooled_f32) else &.{};
            idx_built = i + 1;
        }

        const ple_copy: []f32 = if (staged.ple_conv_f32.len > 0) try self.allocator.dupe(f32, staged.ple_conv_f32) else &.{};
        errdefer if (ple_copy.len > 0) self.allocator.free(ple_copy);

        // Phase 2: Commit staged buffers into live cache. Omitted SWA layers stay strictly untouched.
        for (staged.kv_layers) |l| {
            try self.layers[l.layer_id].appendBhtd(self.allocator, l.n_kv_heads, l.n_tokens, l.head_dim, l.k_bhtd, l.v_bhtd);
            self.layers[l.layer_id].is_global = l.is_global;
        }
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
        self.step = staged.pos_offset + staged.n_tokens;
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
