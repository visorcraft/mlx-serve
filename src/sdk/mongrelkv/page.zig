//! MongrelKV page decoding, FP64 RoPE rebasing, architecture compatibility checks,
//! and two-phase atomic staging for `MKKV` v1/v2, `MHSP` v1/v2, and `CHSP` v1/v2.
//! Consumes the canonical C11 `mongrelkv.h` library directly (zero duplicated wire codec).

const std = @import("std");
const mk = @import("mongrelkv_c");
const security = @import("security.zig");

pub const PageFormat = enum {
    mkkv,
    mhsp,
    chsp,
};

pub const RopeStyle = enum {
    proportional,
    neox,
    norm,
    none,

    pub fn toC(self: RopeStyle) mk.mk_rope_style_t {
        return switch (self) {
            .proportional => mk.MK_ROPE_PROPORTIONAL,
            .neox => mk.MK_ROPE_NEOX,
            .norm => mk.MK_ROPE_NORM,
            .none => mk.MK_ROPE_NONE,
        };
    }
};

pub const LayerSpec = struct {
    kind: enum { full, sliding, gdn, mamba2, other } = .full,
    head_dim: u32 = 0,
    n_kv_heads: u32 = 0,
    rope_dim: u32 = 0,
    rope_base: f64 = 10000.0,
    rope_style: RopeStyle = .neox,
    freq_scale: f64 = 1.0,
    has_k_norm_after_rope: bool = false,
    yarn_ext_factor: f64 = 0.0,
};

pub const ArchFamily = enum {
    standard_or_gemma,
    qwen4_hybrid,
    nemotron_h_cascade,
    other,
};

/// Engine-agnostic model geometry descriptor for fail-closed compatibility checks.
pub const ModelGeometry = struct {
    arch: ArchFamily = .standard_or_gemma,
    model_type: []const u8 = "",
    num_hidden_layers: u32 = 0,
    num_kv_shared_layers: u32 = 0,
    is_looped: bool = false,
    hidden_size: u32 = 0,
    vocab_size: u32 = 0,
    max_context: u32 = 0,
    n_kv_heads: u32 = 0,
    global_n_kv_heads: u32 = 0,
    head_dim: u32 = 0,
    global_head_dim: u32 = 0,
    has_sliding_window: bool = false,
    sliding_window: u32 = 0,
    sliding_window_pattern: u32 = 0,
    rope_proportional: bool = false,
    rope_theta: f64 = 1000000.0,
    rope_local_base: f64 = 10000.0,
    partial_rotary_factor_global: f64 = 0.25,
    freq_scale: f64 = 1.0,
    has_k_norm_after_rope: bool = false,
    yarn_ext_factor: f64 = 0.0,
    /// Optional exact per-layer descriptors; when empty, derived from model fields above.
    layers: []const LayerSpec = &.{},
    /// Qwen4 GDN/QSA/PLE geometry (when `arch == .qwen4_hybrid`).
    gdn_nk: u32 = 0,
    gdn_nv: u32 = 0,
    gdn_dk: u32 = 0,
    gdn_dv: u32 = 0,
    gdn_dconv: u32 = 0,
    ple_index: u32 = 0,
    ple_conv_k: u32 = 0,
    ple_ngram: u32 = 0,
    hc: u32 = 0,
    idx_hd: u32 = 0,
    /// Nemotron-H / Cascade 3 Mamba-2 geometry (when `arch == .nemotron_h_cascade`).
    ssm_conv_kernel: u32 = 0,
    ssm_inner_size: u32 = 0,
    ssm_n_groups: u32 = 0,
    ssm_state_size: u32 = 0,
    ssm_n_heads: u32 = 0,
    ssm_head_dim: u32 = 0,

    /// Number of concrete KV-owning layers (`num_hidden_layers - num_kv_shared_layers`).
    pub fn concreteLayerCount(self: *const ModelGeometry) u32 {
        return self.num_hidden_layers -| self.num_kv_shared_layers;
    }

    pub fn layerSpec(self: *const ModelGeometry, layer_id: u32) LayerSpec {
        if (layer_id < self.layers.len) return self.layers[layer_id];
        const is_global = if (!self.has_sliding_window or self.sliding_window_pattern == 0)
            true
        else
            ((layer_id + 1) % self.sliding_window_pattern) == 0;
        const hd: u32 = if (is_global and self.global_head_dim > 0) self.global_head_dim else self.head_dim;
        const rdim: u32 = if (is_global and self.rope_proportional)
            @intFromFloat(@round(@as(f64, @floatFromInt(hd)) * self.partial_rotary_factor_global))
        else
            hd;
        const nkv: u32 = if (is_global and self.global_n_kv_heads > 0) self.global_n_kv_heads else self.n_kv_heads;
        return .{
            .kind = if (is_global) .full else .sliding,
            .head_dim = hd,
            .n_kv_heads = nkv,
            .rope_dim = rdim,
            .rope_base = if (is_global) self.rope_theta else self.rope_local_base,
            .rope_style = if (is_global and self.rope_proportional) .proportional else .neox,
            .freq_scale = self.freq_scale,
            .has_k_norm_after_rope = self.has_k_norm_after_rope,
            .yarn_ext_factor = self.yarn_ext_factor,
        };
    }
};

/// Dynamic MongrelKV capability descriptor derived from a loaded model's geometry (never hardcoded to Bolt).
pub const Capabilities = struct {
    arch: ArchFamily,
    supports_mkkv: bool,
    supports_mhsp: bool,
    supports_chsp: bool,
    supports_inject: bool,
    supports_extract: bool,
    is_looped: bool,
    concrete_layers: u32,
    global_attn_layers: u32,
    sliding_attn_layers: u32,
    gdn_layers: u32,
    mamba2_layers: u32,
    ple_layer_index: ?u32,
};

/// Dynamically inspect a model geometry and report supported MongrelKV formats & layer counts.
pub fn describeCapabilities(geo: *const ModelGeometry) Capabilities {
    const concrete = geo.concreteLayerCount();
    var n_full: u32 = 0;
    var n_sliding: u32 = 0;
    var n_gdn: u32 = 0;
    var n_mamba: u32 = 0;
    for (0..concrete) |i| {
        const spec = geo.layerSpec(@intCast(i));
        switch (spec.kind) {
            .full => n_full += 1,
            .sliding => n_sliding += 1,
            .gdn => n_gdn += 1,
            .mamba2 => n_mamba += 1,
            .other => {},
        }
    }
    const supports_mkkv = !geo.is_looped and geo.arch == .standard_or_gemma and n_full > 0 and n_gdn == 0 and n_mamba == 0;
    const supports_mhsp = !geo.is_looped and geo.arch == .qwen4_hybrid and (n_full > 0 or n_gdn > 0);
    const supports_chsp = !geo.is_looped and geo.arch == .nemotron_h_cascade and (n_mamba > 0 or n_full > 0);
    const any = supports_mkkv or supports_mhsp or supports_chsp;
    return .{
        .arch = geo.arch,
        .supports_mkkv = supports_mkkv,
        .supports_mhsp = supports_mhsp,
        .supports_chsp = supports_chsp,
        .supports_inject = any,
        .supports_extract = any,
        .is_looped = geo.is_looped,
        .concrete_layers = concrete,
        .global_attn_layers = n_full,
        .sliding_attn_layers = n_sliding,
        .gdn_layers = n_gdn,
        .mamba2_layers = n_mamba,
        .ple_layer_index = if (supports_mhsp and geo.ple_conv_k > 0) geo.ple_index else null,
    };
}

pub const HydrateError = error{
    UnknownMagic,
    DecodeFailed,
    NonFiniteValue,
    UnsupportedArchitecture,
    UnsupportedPosOffset,
    UnsupportedRopeRebase,
    GeometryMismatch,
    HybridFingerprintMismatch,
    ContextOverflow,
    ToctouMismatch,
    OutOfMemory,
};

/// Staged K/V layer in engine `[1, n_kv_heads, n_tokens, head_dim]` contiguous FP32 order.
pub const StagedKvLayer = struct {
    layer_id: u32,
    is_global: bool,
    n_kv_heads: u32,
    n_tokens: u32,
    head_dim: u32,
    k_bhtd: []f32,
    v_bhtd: []f32,

    pub fn deinit(self: *StagedKvLayer, allocator: std.mem.Allocator) void {
        allocator.free(self.k_bhtd);
        allocator.free(self.v_bhtd);
    }
};

pub const StagedQsaIndexer = struct {
    layer_id: u32,
    idx_hd: u32,
    pool_stride: u32,
    n_pool: u32,
    ring_f32: []f32,
    pooled_f32: []f32,

    pub fn deinit(self: *StagedQsaIndexer, allocator: std.mem.Allocator) void {
        allocator.free(self.ring_f32);
        allocator.free(self.pooled_f32);
    }
};

pub const StagedRecurrentLayer = struct {
    layer_id: u32,
    conv_rows: u32,
    conv_dim: u32,
    conv_f32: []f32,
    state_d0: u32, // GDN: nv; Mamba2: ssm_n_heads
    state_d1: u32, // GDN: dv; Mamba2: ssm_head_dim
    state_d2: u32, // GDN: dk; Mamba2: ssm_state_size
    state_f32: []f32,

    pub fn deinit(self: *StagedRecurrentLayer, allocator: std.mem.Allocator) void {
        allocator.free(self.conv_f32);
        allocator.free(self.state_f32);
    }
};

/// Fully decoded, validated, RoPE-rebased, finite CPU-side hydration plan (Phase 1 of two-phase atomic injection).
/// Also holds scheduler-pinned `page_sha256` + `page_crc32` + raw wire digest check for worker-side TOCTOU verification.
pub const StagedHydration = struct {
    allocator: std.mem.Allocator,
    format: PageFormat,
    version: u16,
    n_tokens: u32,
    pos_offset: u32,
    captured_token_origin: u32,
    sparse_swa_compacted: bool,
    page_crc32: u32,
    page_sha256: [64]u8,
    isolation_salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
    cache_variant: u64,
    /// Checksum over all staged FP32 payload bytes so worker-side Phase 2 can detect any corruption/TOCTOU.
    staged_sha256: [64]u8,

    kv_layers: []StagedKvLayer = &.{},
    qsa_indexers: []StagedQsaIndexer = &.{},
    recurrent_layers: []StagedRecurrentLayer = &.{},

    // MHSP PLE + token history + nextn hidden
    ple_layer_id: u32 = 0,
    ple_conv_rows: u32 = 0,
    ple_conv_dim: u32 = 0,
    ple_conv_f32: []f32 = &.{},
    tok_hist: []i32 = &.{},
    last_h_nextn_f32: []f32 = &.{},
    has_mtp_layer: bool = false,

    // CHSP last_hidden
    last_hidden_f32: []f32 = &.{},
    chsp_rope_dim: u32 = 0,

    pub fn deinit(self: *StagedHydration) void {
        for (self.kv_layers) |*l| l.deinit(self.allocator);
        if (self.kv_layers.len > 0) self.allocator.free(self.kv_layers);
        for (self.qsa_indexers) |*q| q.deinit(self.allocator);
        if (self.qsa_indexers.len > 0) self.allocator.free(self.qsa_indexers);
        for (self.recurrent_layers) |*r| r.deinit(self.allocator);
        if (self.recurrent_layers.len > 0) self.allocator.free(self.recurrent_layers);
        if (self.ple_conv_f32.len > 0) self.allocator.free(self.ple_conv_f32);
        if (self.tok_hist.len > 0) self.allocator.free(self.tok_hist);
        if (self.last_h_nextn_f32.len > 0) self.allocator.free(self.last_h_nextn_f32);
        if (self.last_hidden_f32.len > 0) self.allocator.free(self.last_hidden_f32);
        self.* = undefined;
    }

    /// Re-verify staged tensor digest before mutating any live GPU/cache tensor (Phase 2 TOCTOU guard).
    pub fn verifyStagedIntegrity(self: *const StagedHydration, pinned_sha256: []const u8, pinned_crc32: u32) HydrateError!void {
        if (self.page_crc32 != pinned_crc32) return error.ToctouMismatch;
        const ok = security.ctEqHex32(&self.page_sha256, pinned_sha256) catch return error.ToctouMismatch;
        if (!ok) return error.ToctouMismatch;
        const recomputed = computeStagedDigest(self);
        const staged_ok = security.ctEqHex32(&self.staged_sha256, &recomputed) catch return error.ToctouMismatch;
        if (!staged_ok) return error.ToctouMismatch;
    }
};

pub fn detectFormat(bytes: []const u8) ?PageFormat {
    const fmt = mk.mk_detect_format(if (bytes.len == 0) null else bytes.ptr, bytes.len);
    return switch (fmt) {
        mk.MK_FORMAT_MKKV => .mkkv,
        mk.MK_FORMAT_MHSP => .mhsp,
        mk.MK_FORMAT_CHSP => .chsp,
        else => null,
    };
}

/// Linearize the chronological trailing `tail_rows = @min(n_pos, @min(max_rows, ring_rows))`
/// rows ending at logical position `n_pos` from an `MHSP` circular `indexer_ring` indexed by `pos % ring_rows`
/// (typically 64 entries, `pos & 63`).
pub fn linearizeCircularQsaRing(
    allocator: std.mem.Allocator,
    ring_f32: []const f32,
    idx_hd: u32,
    n_pos: u32,
    max_rows: u32,
) HydrateError!struct { rows: u32, data: []f32 } {
    if (idx_hd == 0 or n_pos == 0 or max_rows == 0 or ring_f32.len == 0) {
        return .{ .rows = 0, .data = &.{} };
    }
    const hd: usize = idx_hd;
    if (ring_f32.len % hd != 0) return error.GeometryMismatch;
    const ring_rows: usize = ring_f32.len / hd;
    if (ring_rows == 0) return error.GeometryMismatch;
    const tail_rows: usize = @min(@as(usize, n_pos), @min(@as(usize, max_rows), ring_rows));
    const start_pos: usize = @as(usize, n_pos) - tail_rows;
    const out = allocator.alloc(f32, tail_rows * hd) catch return error.OutOfMemory;
    for (0..tail_rows) |m| {
        const slot = (start_pos + m) % ring_rows;
        @memcpy(out[m * hd .. (m + 1) * hd], ring_f32[slot * hd .. (slot + 1) * hd]);
    }
    return .{ .rows = @intCast(tail_rows), .data = out };
}

/// Extract the exact trailing `ctx_len = @min(8, ngram_size -| 1)` PLE token history,
/// left-padding with `eos_token_id` when `tok_hist.len < ctx_len` (matching `qwen4_exp/ple.zig`).
pub fn extractPlePrevTail(tok_hist: []const i32, ngram_size: u32, eos_token_id: u32) [8]u32 {
    var out: [8]u32 = @splat(eos_token_id);
    const ctx_len: usize = @min(out.len, @as(usize, ngram_size -| 1));
    if (ctx_len == 0 or tok_hist.len == 0) return out;
    const take: usize = @min(ctx_len, tok_hist.len);
    const src_start: usize = tok_hist.len - take;
    const dst_start: usize = ctx_len - take;
    for (0..take) |i| {
        const raw = tok_hist[src_start + i];
        out[dst_start + i] = if (raw >= 0) @intCast(raw) else eos_token_id;
    }
    return out;
}

/// Transpose `[T, H, D]` (MongrelKV wire layout) to `[1, H, T, D]` (engine KVCache layout)
/// while verifying every element is finite.
pub fn transposeThdToBhtdChecked(
    src_thd: []const f32,
    dst_bhtd: []f32,
    n_tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
) HydrateError!void {
    const expected = n_tokens * n_kv_heads * head_dim;
    if (src_thd.len != expected or dst_bhtd.len != expected) return error.GeometryMismatch;
    for (0..n_tokens) |t| {
        for (0..n_kv_heads) |h| {
            const src_off = (t * n_kv_heads + h) * head_dim;
            const dst_off = (h * n_tokens + t) * head_dim;
            for (0..head_dim) |d| {
                const v = src_thd[src_off + d];
                if (!std.math.isFinite(v)) return error.NonFiniteValue;
                dst_bhtd[dst_off + d] = v;
            }
        }
    }
}

/// Transpose `[1, H, T, D]` (engine KVCache layout) to `[T, H, D]` (MongrelKV wire layout)
/// while verifying every element is finite.
pub fn transposeBhtdToThdChecked(
    src_bhtd: []const f32,
    dst_thd: []f32,
    n_tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
) HydrateError!void {
    const expected = n_tokens * n_kv_heads * head_dim;
    if (src_bhtd.len != expected or dst_thd.len != expected) return error.GeometryMismatch;
    for (0..n_tokens) |t| {
        for (0..n_kv_heads) |h| {
            const src_off = (h * n_tokens + t) * head_dim;
            const dst_off = (t * n_kv_heads + h) * head_dim;
            for (0..head_dim) |d| {
                const v = src_bhtd[src_off + d];
                if (!std.math.isFinite(v)) return error.NonFiniteValue;
                dst_thd[dst_off + d] = v;
            }
        }
    }
}

/// Apply canonical FP64-accumulated RoPE rebasing to `[n_vecs, head_dim]` keys via `mk_rope_rebase_keys_f32_checked`.
pub fn rebaseRopeKeysF32(
    keys: []f32,
    n_vecs: usize,
    delta_pos: i64,
    style: RopeStyle,
    head_dim: usize,
    rope_dim: usize,
    rope_base: f64,
    freq_scale: f64,
    has_k_norm_after_rope: bool,
    yarn_ext_factor: f64,
) HydrateError!void {
    if (delta_pos != 0 and yarn_ext_factor != 0.0) return error.UnsupportedRopeRebase;
    var params: mk.mk_rope_params_t = .{
        .style = style.toC(),
        .head_dim = head_dim,
        .rope_dim = rope_dim,
        .rope_base = rope_base,
        .freq_scale = freq_scale,
        .has_k_norm_after_rope = if (has_k_norm_after_rope) 1 else 0,
        .ext_factor = yarn_ext_factor,
        .freq_factors = null,
        .freq_factors_len = 0,
    };
    const st = mk.mk_rope_rebase_keys_f32_checked(if (keys.len == 0) null else keys.ptr, keys.len, n_vecs, delta_pos, &params);
    if (st == mk.MK_OK) return;
    if (st == mk.MK_ERR_NON_FINITE) return error.NonFiniteValue;
    if (st == mk.MK_ERR_UNSUPPORTED) return error.UnsupportedRopeRebase;
    return error.DecodeFailed;
}

pub const StageOptions = struct {
    pos_offset: u32 = 0,
    tenant_id: []const u8 = "",
    strict_bolt_geometry: bool = false,
    expected_model_fp: ?[32]u8 = null,
    expected_tokenizer_fp: ?[32]u8 = null,
    expected_adapter_fp: ?[32]u8 = null,
    expected_prefix_token_sha256: ?[32]u8 = null,
};

/// Phase 1: Decode, validate geometry/architecture/RoPE/finiteness, and build a complete
/// CPU-side `StagedHydration` without mutating any live GPU/cache state.
pub fn stageVerifiedPage(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
) HydrateError!StagedHydration {
    const fmt = detectFormat(verified.bytes) orelse return error.UnknownMagic;
    const sha_slice = [_][]const u8{&verified.sha256_hex};
    const salt = security.computePrefixCacheIsolationSalt(
        opts.tenant_id,
        &sha_slice,
        if (verified.system_prompt_sha256) |*s| s else null,
        if (verified.vo_basis_sha256) |*b| b else null,
        opts.pos_offset,
    );
    var staged = switch (fmt) {
        .mkkv => try stageMkkv(allocator, verified, geo, opts, salt),
        .mhsp => try stageMhsp(allocator, verified, geo, opts, salt),
        .chsp => try stageChsp(allocator, verified, geo, opts, salt),
    };
    staged.staged_sha256 = computeStagedDigest(&staged);
    return staged;
}

fn parseMkkvCompat(
    allocator: std.mem.Allocator,
    bytes: []const u8,
    strict_bolt_geometry: bool,
    out_page: *mk.mk_mkkv_page_t,
    out_zig_layers: *?[]mk.mk_mkkv_layer_view_t,
) HydrateError!void {
    out_zig_layers.* = null;
    if (bytes.len >= mk.MK_MKKV_HEADER_BYTES and std.mem.eql(u8, bytes[0..4], "MKKV") and bytes[6] == 8) {
        if (bytes.len > security.MAX_PAGE_BYTES) return error.DecodeFailed;
        if (strict_bolt_geometry) return error.GeometryMismatch;
        const version = std.mem.readInt(u16, bytes[4..6], .little);
        const quant_byte = bytes[7];
        const group_size = std.mem.readInt(u16, bytes[8..10], .little);
        const n_kv_heads = std.mem.readInt(u16, bytes[10..12], .little);
        const n_tokens = std.mem.readInt(u32, bytes[12..16], .little);
        const n_layers = std.mem.readInt(u16, bytes[16..18], .little);
        const flags = std.mem.readInt(u16, bytes[18..20], .little);
        if (flags != 0) return error.DecodeFailed;
        if (n_tokens == 0 or n_kv_heads == 0 or n_layers < 1 or n_layers > 64) return error.GeometryMismatch;
        var page_quant: mk.mk_mkkv_quant_t = mk.MK_MKKV_QUANT_BF16;
        var is_mixed_v2: u8 = 0;
        if (version == mk.MK_MKKV_VERSION_V1) {
            page_quant = switch (quant_byte) {
                0 => mk.MK_MKKV_QUANT_BF16,
                1 => mk.MK_MKKV_QUANT_INT8_G32,
                2 => mk.MK_MKKV_QUANT_INT4_G32,
                else => return error.DecodeFailed,
            };
            const exp_gs: u16 = if (page_quant == mk.MK_MKKV_QUANT_BF16) 0 else 32;
            if (group_size != exp_gs) return error.GeometryMismatch;
        } else if (version == mk.MK_MKKV_VERSION_V2) {
            if (quant_byte != mk.MK_MKKV_QUANT_MIXED_V2 or group_size != 0) return error.DecodeFailed;
            is_mixed_v2 = 1;
        } else {
            return error.DecodeFailed;
        }
        const layers = allocator.alloc(mk.mk_mkkv_layer_view_t, n_layers) catch return error.OutOfMemory;
        errdefer allocator.free(layers);
        var pos: usize = mk.MK_MKKV_HEADER_BYTES;
        var expanded_fp32_bytes: u64 = 0;
        var prev_lid: u16 = 0;
        const desc_bytes: usize = if (is_mixed_v2 != 0) mk.MK_MKKV_V2_LAYER_DESC_BYTES else mk.MK_MKKV_V1_LAYER_DESC_BYTES;
        for (0..n_layers) |i| {
            const desc_end = std.math.add(usize, pos, desc_bytes) catch return error.DecodeFailed;
            if (desc_end > bytes.len) return error.DecodeFailed;
            const d = bytes[pos..desc_end];
            pos = desc_end;
            const lid = std.mem.readInt(u16, d[0..2], .little);
            const hd = std.mem.readInt(u16, d[2..4], .little);
            if (hd == 0) return error.GeometryMismatch;
            if (i > 0 and lid <= prev_lid) return error.GeometryMismatch;
            prev_lid = lid;
            var lq: mk.mk_mkkv_quant_t = page_quant;
            var k_len: usize = 0;
            var v_len: usize = 0;
            var ks_len: usize = 0;
            var vs_len: usize = 0;
            if (is_mixed_v2 == 0) {
                if (d[4] != 1 or d[5] != 0) return error.DecodeFailed;
                k_len = std.mem.readInt(u32, d[6..10], .little);
                v_len = std.mem.readInt(u32, d[10..14], .little);
                ks_len = std.mem.readInt(u32, d[14..18], .little);
                vs_len = std.mem.readInt(u32, d[18..22], .little);
            } else {
                lq = switch (d[4]) {
                    1 => mk.MK_MKKV_QUANT_BF16,
                    2 => mk.MK_MKKV_QUANT_INT8_G32,
                    3 => mk.MK_MKKV_QUANT_INT4_G32,
                    else => return error.DecodeFailed,
                };
                const exp_gs: u8 = if (lq == mk.MK_MKKV_QUANT_BF16) 0 else 32;
                if (d[5] != exp_gs or d[6] != 0 or d[7] != 0) return error.DecodeFailed;
                k_len = std.mem.readInt(u32, d[8..12], .little);
                v_len = std.mem.readInt(u32, d[12..16], .little);
                ks_len = std.mem.readInt(u32, d[16..20], .little);
                vs_len = std.mem.readInt(u32, d[20..24], .little);
            }
            const tmp_el = std.math.mul(u64, n_tokens, n_kv_heads) catch return error.DecodeFailed;
            const n_el64 = std.math.mul(u64, tmp_el, hd) catch return error.DecodeFailed;
            if (n_el64 > std.math.maxInt(usize)) return error.DecodeFailed;
            var exp_dlen: usize = 0;
            var exp_slen: usize = 0;
            if (lq == mk.MK_MKKV_QUANT_BF16) {
                const d64 = std.math.mul(u64, n_el64, 2) catch return error.DecodeFailed;
                if (d64 > security.MAX_PAGE_BYTES) return error.DecodeFailed;
                exp_dlen = @intCast(d64);
                exp_slen = 0;
            } else {
                if ((hd % 32) != 0) return error.GeometryMismatch;
                const s64 = std.math.mul(u64, n_el64 / 32, 2) catch return error.DecodeFailed;
                if (lq == mk.MK_MKKV_QUANT_INT8_G32) {
                    if (n_el64 > security.MAX_PAGE_BYTES or s64 > security.MAX_PAGE_BYTES) return error.DecodeFailed;
                    exp_dlen = @intCast(n_el64);
                } else {
                    if ((n_el64 % 2) != 0) return error.GeometryMismatch;
                    const d64 = n_el64 / 2;
                    if (d64 > security.MAX_PAGE_BYTES or s64 > security.MAX_PAGE_BYTES) return error.DecodeFailed;
                    exp_dlen = @intCast(d64);
                }
                exp_slen = @intCast(s64);
            }
            if (k_len != exp_dlen or v_len != exp_dlen or ks_len != exp_slen or vs_len != exp_slen) return error.GeometryMismatch;
            const layer_fp32 = std.math.mul(u64, n_el64, 8) catch return error.DecodeFailed;
            expanded_fp32_bytes = std.math.add(u64, expanded_fp32_bytes, layer_fp32) catch return error.DecodeFailed;
            if (expanded_fp32_bytes > security.MAX_PAGE_BYTES) return error.DecodeFailed;
            const k_end = std.math.add(usize, pos, exp_dlen) catch return error.DecodeFailed;
            if (k_end > bytes.len) return error.DecodeFailed;
            const k_ptr = bytes[pos..k_end].ptr;
            pos = k_end;
            const v_end = std.math.add(usize, pos, exp_dlen) catch return error.DecodeFailed;
            if (v_end > bytes.len) return error.DecodeFailed;
            const v_ptr = bytes[pos..v_end].ptr;
            pos = v_end;
            const ks_end = std.math.add(usize, pos, exp_slen) catch return error.DecodeFailed;
            if (ks_end > bytes.len) return error.DecodeFailed;
            const ks_ptr = if (exp_slen > 0) bytes[pos..ks_end].ptr else null;
            pos = ks_end;
            const vs_end = std.math.add(usize, pos, exp_slen) catch return error.DecodeFailed;
            if (vs_end > bytes.len) return error.DecodeFailed;
            const vs_ptr = if (exp_slen > 0) bytes[pos..vs_end].ptr else null;
            pos = vs_end;
            layers[i] = .{
                .layer_id = lid,
                .head_dim = hd,
                .is_global = 1,
                .quant = lq,
                .k_data = k_ptr,
                .k_data_len = exp_dlen,
                .v_data = v_ptr,
                .v_data_len = exp_dlen,
                .k_scales_f16 = ks_ptr,
                .k_scales_len = exp_slen,
                .v_scales_f16 = vs_ptr,
                .v_scales_len = exp_slen,
            };
        }
        if (pos != bytes.len) return error.DecodeFailed;
        out_page.* = .{
            .version = version,
            .scope = @intCast(8),
            .page_quant = page_quant,
            .group_size = group_size,
            .n_kv_heads = n_kv_heads,
            .n_tokens = n_tokens,
            .n_layers = n_layers,
            .is_mixed_v2 = is_mixed_v2,
            .layers = layers.ptr,
        };
        out_zig_layers.* = layers;
        return;
    }
    const st = mk.mk_mkkv_parse(
        bytes.ptr,
        bytes.len,
        if (strict_bolt_geometry) 1 else 0,
        out_page,
    );
    if (st != mk.MK_OK) return mapCStatus(st);
}

fn stageMkkv(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
    salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
) HydrateError!StagedHydration {
    var page: mk.mk_mkkv_page_t = undefined;
    var zig_layers: ?[]mk.mk_mkkv_layer_view_t = null;
    try parseMkkvCompat(allocator, verified.bytes, opts.strict_bolt_geometry, &page, &zig_layers);
    defer {
        if (zig_layers) |zl| {
            allocator.free(zl);
        } else {
            mk.mk_mkkv_page_free(&page);
        }
    }

    if (geo.is_looped or geo.arch != .standard_or_gemma) return error.UnsupportedArchitecture;
    const concrete_layers = geo.concreteLayerCount();
    if (concrete_layers == 0 or page.n_kv_heads == 0) return error.GeometryMismatch;
    if (geo.layers.len == 0 and geo.global_n_kv_heads == 0 and (geo.n_kv_heads == 0 or page.n_kv_heads != geo.n_kv_heads)) return error.GeometryMismatch;
    const end_pos = std.math.add(u64, opts.pos_offset, page.n_tokens) catch return error.ContextOverflow;
    if (geo.max_context > 0 and end_pos >= geo.max_context) return error.ContextOverflow;

    const delta_pos: i64 = @as(i64, opts.pos_offset) - @as(i64, verified.captured_token_origin);
    const n_layers: usize = page.n_layers;
    if (n_layers == 0) return error.GeometryMismatch;

    const seen = allocator.alloc(bool, concrete_layers) catch return error.OutOfMemory;
    defer allocator.free(seen);
    @memset(seen, false);

    var has_local = false;
    var page_global_count: u32 = 0;
    var page_sliding_count: u32 = 0;
    for (0..n_layers) |i| {
        const lv = page.layers[i];
        if (lv.layer_id >= concrete_layers) return error.GeometryMismatch;
        if (seen[lv.layer_id]) return error.GeometryMismatch;
        seen[lv.layer_id] = true;
        const lspec = geo.layerSpec(lv.layer_id);
        if (lspec.kind == .gdn or lspec.kind == .mamba2 or lspec.kind == .other) return error.UnsupportedArchitecture;
        const model_is_global = (lspec.kind == .full);
        const page_is_global = (lv.is_global != 0);
        // Symmetric is_global check: global page layer MUST target full attention, local MUST target sliding.
        if (page_is_global != model_is_global) return error.GeometryMismatch;
        if (page_is_global) {
            page_global_count += 1;
        } else {
            has_local = true;
            page_sliding_count += 1;
        }
        if (lspec.head_dim > 0 and lv.head_dim != lspec.head_dim) return error.GeometryMismatch;
        const exp_kv_heads = if (lspec.n_kv_heads > 0) lspec.n_kv_heads else geo.n_kv_heads;
        if (exp_kv_heads == 0 or page.n_kv_heads != exp_kv_heads) return error.GeometryMismatch;
    }
    // `spec/MKKV-v2.md` §6: non-zero delta_pos or pos_offset MUST fail closed on pages containing local SWA layers.
    if (delta_pos != 0 and has_local) return error.UnsupportedRopeRebase;
    if (opts.pos_offset > 0 and has_local) return error.UnsupportedPosOffset;

    // Enforce full-global coverage AND all-or-zero SWA coverage across all concrete KV-owning layers so
    // no attention layer type is ever left at inconsistent sequence offsets (unless caller explicitly
    // opts out for legacy donor/partial-SWA conformance scopes).
    var model_global_count: u32 = 0;
    var model_sliding_count: u32 = 0;
    for (0..concrete_layers) |li| {
        switch (geo.layerSpec(@intCast(li)).kind) {
            .full => model_global_count += 1,
            .sliding => model_sliding_count += 1,
            else => {},
        }
    }
    if (page_global_count != model_global_count) return error.GeometryMismatch;
    if (page_sliding_count != 0 and page_sliding_count != model_sliding_count) return error.GeometryMismatch;

    var kv_layers = allocator.alloc(StagedKvLayer, n_layers) catch return error.OutOfMemory;
    var built: usize = 0;
    errdefer {
        for (kv_layers[0..built]) |*l| l.deinit(allocator);
        allocator.free(kv_layers);
    }

    for (0..n_layers) |i| {
        const lv = page.layers[i];
        const elems = std.math.mul(usize, @as(usize, page.n_tokens), std.math.mul(usize, @as(usize, page.n_kv_heads), @as(usize, lv.head_dim)) catch return error.GeometryMismatch) catch return error.GeometryMismatch;
        const k_thd = allocator.alloc(f32, elems) catch return error.OutOfMemory;
        defer allocator.free(k_thd);
        const v_thd = allocator.alloc(f32, elems) catch return error.OutOfMemory;
        defer allocator.free(v_thd);

        const dst = mk.mk_mkkv_dequantize_layer(&page, i, k_thd.ptr, v_thd.ptr, elems);
        if (dst != mk.MK_OK) return mapCStatus(dst);

        const lspec = geo.layerSpec(lv.layer_id);
        if (delta_pos != 0) {
            const n_vecs = @as(usize, page.n_tokens) * @as(usize, page.n_kv_heads);
            try rebaseRopeKeysF32(
                k_thd,
                n_vecs,
                delta_pos,
                lspec.rope_style,
                lv.head_dim,
                lspec.rope_dim,
                lspec.rope_base,
                lspec.freq_scale,
                lspec.has_k_norm_after_rope,
                lspec.yarn_ext_factor,
            );
        }

        const k_bhtd = allocator.alloc(f32, elems) catch return error.OutOfMemory;
        errdefer allocator.free(k_bhtd);
        const v_bhtd = allocator.alloc(f32, elems) catch return error.OutOfMemory;
        errdefer allocator.free(v_bhtd);

        try transposeThdToBhtdChecked(k_thd, k_bhtd, page.n_tokens, page.n_kv_heads, lv.head_dim);
        try transposeThdToBhtdChecked(v_thd, v_bhtd, page.n_tokens, page.n_kv_heads, lv.head_dim);

        kv_layers[i] = .{
            .layer_id = lv.layer_id,
            .is_global = lv.is_global != 0,
            .n_kv_heads = page.n_kv_heads,
            .n_tokens = page.n_tokens,
            .head_dim = lv.head_dim,
            .k_bhtd = k_bhtd,
            .v_bhtd = v_bhtd,
        };
        built = i + 1;
    }

    const sparse_swa = geo.has_sliding_window and n_layers < geo.num_hidden_layers;
    return .{
        .allocator = allocator,
        .format = .mkkv,
        .version = page.version,
        .n_tokens = page.n_tokens,
        .pos_offset = opts.pos_offset,
        .captured_token_origin = verified.captured_token_origin,
        .sparse_swa_compacted = sparse_swa,
        .page_crc32 = verified.crc32,
        .page_sha256 = verified.sha256_hex,
        .isolation_salt = salt,
        .cache_variant = security.variantFromIsolationSalt(&salt),
        .staged_sha256 = @splat('0'),
        .kv_layers = kv_layers,
    };
}

fn verifyHybridEnvelopeFingerprints(env: *const mk.mk_hybrid_envelope_t, opts: StageOptions) HydrateError!void {
    if (opts.expected_model_fp != null and opts.expected_tokenizer_fp != null) {
        const st = mk.mk_hybrid_envelope_verify_fingerprints(
            env,
            &opts.expected_model_fp.?,
            &opts.expected_tokenizer_fp.?,
            if (opts.expected_adapter_fp) |*p| p else null,
        );
        if (st != mk.MK_OK) return error.HybridFingerprintMismatch;
    } else {
        if (opts.expected_model_fp) |exp| {
            if (mk.mk_ct_eq(&env.model_fingerprint, &exp, 32) == 0) return error.HybridFingerprintMismatch;
        }
        if (opts.expected_tokenizer_fp) |exp| {
            if (mk.mk_ct_eq(&env.tokenizer_fingerprint, &exp, 32) == 0) return error.HybridFingerprintMismatch;
        }
        if (opts.expected_adapter_fp) |exp| {
            if (mk.mk_ct_eq(&env.adapter_fingerprint, &exp, 32) == 0) return error.HybridFingerprintMismatch;
        }
    }
    if (opts.expected_prefix_token_sha256) |exp| {
        if (mk.mk_ct_eq(&env.prefix_token_sha256, &exp, 32) == 0) return error.HybridFingerprintMismatch;
    }
}

fn stageMhsp(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
    salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
) HydrateError!StagedHydration {
    // Fail closed on any architecture other than non-looped Qwen4 hybrid (`MHSP`).
    if (geo.is_looped or geo.arch != .qwen4_hybrid) return error.UnsupportedArchitecture;
    if (opts.pos_offset != 0 or verified.captured_token_origin != 0) return error.UnsupportedPosOffset;

    var page: mk.mk_mhsp_page_t = undefined;
    const st = mk.mk_mhsp_decode(verified.bytes.ptr, verified.bytes.len, &page);
    if (st != mk.MK_OK) return mapCStatus(st);
    defer mk.mk_mhsp_page_free(&page);

    try verifyHybridEnvelopeFingerprints(&page.envelope, opts);

    const h = page.header;
    if (geo.num_hidden_layers > 0 and h.n_layers != geo.num_hidden_layers) return error.GeometryMismatch;
    if (geo.hidden_size > 0 and h.hidden != geo.hidden_size) return error.GeometryMismatch;
    if (geo.vocab_size > 0 and h.vocab != geo.vocab_size) return error.GeometryMismatch;
    if (geo.n_kv_heads > 0 and h.n_kv_heads != geo.n_kv_heads) return error.GeometryMismatch;
    if (geo.head_dim > 0 and h.head_dim != geo.head_dim) return error.GeometryMismatch;
    if (geo.gdn_nk > 0 and h.gdn_nk != geo.gdn_nk) return error.GeometryMismatch;
    if (geo.gdn_nv > 0 and h.gdn_nv != geo.gdn_nv) return error.GeometryMismatch;
    if (geo.gdn_dk > 0 and h.gdn_dk != geo.gdn_dk) return error.GeometryMismatch;
    if (geo.gdn_dv > 0 and h.gdn_dv != geo.gdn_dv) return error.GeometryMismatch;
    if (geo.gdn_dconv > 0 and h.gdn_dconv != geo.gdn_dconv) return error.GeometryMismatch;
    if (geo.max_context > 0 and page.envelope.n_pos >= geo.max_context) return error.ContextOverflow;

    // Track seen layer_ids per layer_type so duplicate layer_ids always fail closed.
    const seen_layer = allocator.alloc(bool, h.n_layers) catch return error.OutOfMemory;
    defer allocator.free(seen_layer);
    @memset(seen_layer, false);
    var seen_mtp = false;

    var kv_list: std.ArrayList(StagedKvLayer) = .empty;
    errdefer {
        for (kv_list.items) |*l| l.deinit(allocator);
        kv_list.deinit(allocator);
    }
    var idx_list: std.ArrayList(StagedQsaIndexer) = .empty;
    errdefer {
        for (idx_list.items) |*q| q.deinit(allocator);
        idx_list.deinit(allocator);
    }
    var rec_list: std.ArrayList(StagedRecurrentLayer) = .empty;
    errdefer {
        for (rec_list.items) |*r| r.deinit(allocator);
        rec_list.deinit(allocator);
    }

    const gdn_c: u32 = 2 * h.gdn_nk * h.gdn_dk + h.gdn_nv * h.gdn_dv;
    const kv_elems: usize = @as(usize, page.envelope.n_pos) * @as(usize, h.n_kv_heads) * @as(usize, h.head_dim);

    for (0..page.n_layer_rows) |i| {
        const layer = page.layers[i];
        const row = layer.row;
        if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_MTP) {
            if (seen_mtp) return error.GeometryMismatch;
            seen_mtp = true;
            continue;
        }
        if (row.layer_id >= h.n_layers) return error.GeometryMismatch;
        if (seen_layer[row.layer_id]) return error.GeometryMismatch;
        seen_layer[row.layer_id] = true;
        if (geo.layers.len > 0) {
            const lkind = geo.layerSpec(row.layer_id).kind;
            if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_QSA and lkind != .full) return error.GeometryMismatch;
            if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_GDN and lkind != .gdn) return error.GeometryMismatch;
        }
        if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_QSA) {
            if (page.envelope.n_pos > 0 and (row.presence & mk.MK_MHSP_PRESENCE_KV) == 0) {
                return error.GeometryMismatch;
            }
            if ((row.presence & mk.MK_MHSP_PRESENCE_KV) != 0) {
                const k_thd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
                defer allocator.free(k_thd);
                const v_thd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
                defer allocator.free(v_thd);
                const kst = mk.mk_hybrid_kv_dequantize(layer.k_bytes, layer.kv_bytes_len, h.kv_type, page.envelope.n_pos, h.n_kv_heads, h.head_dim, k_thd.ptr, kv_elems);
                if (kst != mk.MK_OK) return mapCStatus(kst);
                const vst = mk.mk_hybrid_kv_dequantize(layer.v_bytes, layer.kv_bytes_len, h.kv_type, page.envelope.n_pos, h.n_kv_heads, h.head_dim, v_thd.ptr, kv_elems);
                if (vst != mk.MK_OK) return mapCStatus(vst);

                const k_bhtd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
                errdefer allocator.free(k_bhtd);
                const v_bhtd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
                errdefer allocator.free(v_bhtd);
                try transposeThdToBhtdChecked(k_thd, k_bhtd, page.envelope.n_pos, h.n_kv_heads, h.head_dim);
                try transposeThdToBhtdChecked(v_thd, v_bhtd, page.envelope.n_pos, h.n_kv_heads, h.head_dim);
                kv_list.append(allocator, .{
                    .layer_id = row.layer_id,
                    .is_global = true,
                    .n_kv_heads = h.n_kv_heads,
                    .n_tokens = page.envelope.n_pos,
                    .head_dim = h.head_dim,
                    .k_bhtd = k_bhtd,
                    .v_bhtd = v_bhtd,
                }) catch return error.OutOfMemory;
            }
            if (page.envelope.n_pos > 0 and h.idx_hd > 0 and (row.presence & mk.MK_MHSP_PRESENCE_INDEXER) == 0) {
                return error.GeometryMismatch;
            }
            if ((row.presence & mk.MK_MHSP_PRESENCE_INDEXER) != 0) {
                const ring = try dupeFiniteF32(allocator, layer.indexer_ring, layer.indexer_ring_len);
                errdefer allocator.free(ring);
                const pooled = try dupeFiniteF32(allocator, layer.indexer_pooled_keys, layer.indexer_pooled_len);
                errdefer allocator.free(pooled);
                idx_list.append(allocator, .{
                    .layer_id = row.layer_id,
                    .idx_hd = h.idx_hd,
                    .pool_stride = row.pool_stride,
                    .n_pool = row.n_pool,
                    .ring_f32 = ring,
                    .pooled_f32 = pooled,
                }) catch return error.OutOfMemory;
            }
        } else if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_GDN) {
            if (page.envelope.n_pos > 0 and ((row.presence & mk.MK_MHSP_PRESENCE_CONV) == 0 or (row.presence & mk.MK_MHSP_PRESENCE_GDN) == 0)) {
                return error.GeometryMismatch;
            }
            const conv: []f32 = if ((row.presence & mk.MK_MHSP_PRESENCE_CONV) != 0)
                try dupeFiniteF32(allocator, layer.gdn_conv_state, layer.gdn_conv_len)
            else
                &.{};
            errdefer if (conv.len > 0) allocator.free(conv);
            const gdn: []f32 = if ((row.presence & mk.MK_MHSP_PRESENCE_GDN) != 0)
                try dupeFiniteF32(allocator, layer.gdn_state, layer.gdn_state_len)
            else
                &.{};
            errdefer if (gdn.len > 0) allocator.free(gdn);
            rec_list.append(allocator, .{
                .layer_id = row.layer_id,
                .conv_rows = h.gdn_dconv -| 1,
                .conv_dim = gdn_c,
                .conv_f32 = conv,
                .state_d0 = h.gdn_nv,
                .state_d1 = h.gdn_dv,
                .state_d2 = h.gdn_dk,
                .state_f32 = gdn,
            }) catch return error.OutOfMemory;
        }
    }

    const ple_conv = try dupeFiniteF32(allocator, page.ple_conv, page.ple_conv_len);
    errdefer if (ple_conv.len > 0) allocator.free(ple_conv);
    const nextn = try dupeFiniteF32(allocator, page.last_h_nextn, page.last_h_nextn_len);
    errdefer if (nextn.len > 0) allocator.free(nextn);
    const tok_hist: []i32 = if (page.tok_hist_len > 0) blk: {
        const buf = allocator.alloc(i32, page.tok_hist_len) catch return error.OutOfMemory;
        errdefer allocator.free(buf);
        const vocab_bound: u32 = if (geo.vocab_size > 0) geo.vocab_size else h.vocab;
        for (0..page.tok_hist_len) |ti| {
            const tv = page.tok_hist[ti];
            if (tv < 0 or (vocab_bound > 0 and @as(u32, @intCast(tv)) >= vocab_bound)) {
                return error.GeometryMismatch;
            }
            buf[ti] = tv;
        }
        break :blk buf;
    } else &.{};
    errdefer if (tok_hist.len > 0) allocator.free(tok_hist);

    return .{
        .allocator = allocator,
        .format = .mhsp,
        .version = page.envelope.version,
        .n_tokens = page.envelope.n_pos,
        .pos_offset = 0,
        .captured_token_origin = 0,
        .sparse_swa_compacted = false,
        .page_crc32 = verified.crc32,
        .page_sha256 = verified.sha256_hex,
        .isolation_salt = salt,
        .cache_variant = security.variantFromIsolationSalt(&salt),
        .staged_sha256 = @splat('0'),
        .kv_layers = kv_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .qsa_indexers = idx_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .recurrent_layers = rec_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .ple_layer_id = h.ple_index,
        .ple_conv_rows = (h.ple_conv_k -| 1) * h.ple_ngram,
        .ple_conv_dim = h.hc * h.hidden,
        .ple_conv_f32 = ple_conv,
        .tok_hist = tok_hist,
        .last_h_nextn_f32 = nextn,
        .has_mtp_layer = h.has_mtp != 0,
    };
}

fn stageChsp(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
    salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
) HydrateError!StagedHydration {
    // Fail closed on any architecture other than Nemotron-H / Cascade 3 (`CHSP`).
    if (geo.arch != .nemotron_h_cascade) return error.UnsupportedArchitecture;
    if (opts.pos_offset != 0 or verified.captured_token_origin != 0) return error.UnsupportedPosOffset;

    var page: mk.mk_chsp_page_t = undefined;
    const st = mk.mk_chsp_decode(verified.bytes.ptr, verified.bytes.len, &page);
    if (st != mk.MK_OK) return mapCStatus(st);
    defer mk.mk_chsp_page_free(&page);

    try verifyHybridEnvelopeFingerprints(&page.envelope, opts);

    const h = page.header;
    if (geo.hidden_size > 0 and h.hidden != geo.hidden_size) return error.GeometryMismatch;
    if (geo.n_kv_heads > 0 and h.n_kv_heads != geo.n_kv_heads) return error.GeometryMismatch;
    if (geo.head_dim > 0 and h.head_dim != geo.head_dim) return error.GeometryMismatch;
    if (geo.ssm_conv_kernel > 0 and h.ssm_conv_kernel != geo.ssm_conv_kernel) return error.GeometryMismatch;
    if (geo.ssm_inner_size > 0 and h.ssm_inner_size != geo.ssm_inner_size) return error.GeometryMismatch;
    if (geo.ssm_n_groups > 0 and h.ssm_n_groups != geo.ssm_n_groups) return error.GeometryMismatch;
    if (geo.ssm_state_size > 0 and h.ssm_state_size != geo.ssm_state_size) return error.GeometryMismatch;
    if (geo.ssm_n_heads > 0 and h.ssm_n_heads != geo.ssm_n_heads) return error.GeometryMismatch;
    if (geo.ssm_head_dim > 0 and h.ssm_head_dim != geo.ssm_head_dim) return error.GeometryMismatch;
    if (geo.max_context > 0 and page.envelope.n_pos >= geo.max_context) return error.ContextOverflow;

    // Resolve concrete layer IDs from model layers or `layer_pattern` (`'M'`=Mamba2, `'A'`/`'*'`=Attention).
    var mamba_ids: std.ArrayList(u32) = .empty;
    defer mamba_ids.deinit(allocator);
    var attn_ids: std.ArrayList(u32) = .empty;
    defer attn_ids.deinit(allocator);

    if (geo.layers.len > 0) {
        for (geo.layers, 0..) |lspec, li| {
            switch (lspec.kind) {
                .mamba2 => mamba_ids.append(allocator, @intCast(li)) catch return error.OutOfMemory,
                .full => attn_ids.append(allocator, @intCast(li)) catch return error.OutOfMemory,
                else => {},
            }
        }
    } else if (h.layer_pattern != null and h.layer_pattern_len > 0) {
        const pat = h.layer_pattern[0..h.layer_pattern_len];
        for (pat, 0..) |ch, li| {
            if (ch == 'M') {
                mamba_ids.append(allocator, @intCast(li)) catch return error.OutOfMemory;
            } else if (ch == 'A' or ch == '*') {
                attn_ids.append(allocator, @intCast(li)) catch return error.OutOfMemory;
            }
        }
    } else {
        for (0..page.n_mamba_layers) |i| mamba_ids.append(allocator, @intCast(i)) catch return error.OutOfMemory;
        for (0..page.n_attn_layers) |i| attn_ids.append(allocator, @intCast(page.n_mamba_layers + i)) catch return error.OutOfMemory;
    }

    if (mamba_ids.items.len != page.n_mamba_layers or attn_ids.items.len != page.n_attn_layers) {
        return error.GeometryMismatch;
    }

    var rec_layers = allocator.alloc(StagedRecurrentLayer, page.n_mamba_layers) catch return error.OutOfMemory;
    var rec_built: usize = 0;
    errdefer {
        for (rec_layers[0..rec_built]) |*r| r.deinit(allocator);
        allocator.free(rec_layers);
    }

    const conv_dim: u32 = h.ssm_inner_size + 2 * h.ssm_n_groups * h.ssm_state_size;
    for (0..page.n_mamba_layers) |i| {
        const ml = page.mamba_layers[i];
        const conv = try dupeFiniteF32(allocator, ml.conv_state, ml.conv_len);
        errdefer allocator.free(conv);
        const ssm = try dupeFiniteF32(allocator, ml.ssm_state, ml.ssm_len);
        errdefer allocator.free(ssm);
        rec_layers[i] = .{
            .layer_id = mamba_ids.items[i],
            .conv_rows = h.ssm_conv_kernel -| 1,
            .conv_dim = conv_dim,
            .conv_f32 = conv,
            .state_d0 = h.ssm_n_heads,
            .state_d1 = h.ssm_head_dim,
            .state_d2 = h.ssm_state_size,
            .state_f32 = ssm,
        };
        rec_built = i + 1;
    }

    var kv_layers = allocator.alloc(StagedKvLayer, page.n_attn_layers) catch return error.OutOfMemory;
    var kv_built: usize = 0;
    errdefer {
        for (kv_layers[0..kv_built]) |*k| k.deinit(allocator);
        allocator.free(kv_layers);
    }

    const kv_elems: usize = @as(usize, page.envelope.n_pos) * @as(usize, h.n_kv_heads) * @as(usize, h.head_dim);
    for (0..page.n_attn_layers) |i| {
        const al = page.attn_layers[i];
        const k_thd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
        defer allocator.free(k_thd);
        const v_thd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
        defer allocator.free(v_thd);
        const kst = mk.mk_hybrid_kv_dequantize(al.k_bytes, al.kv_bytes_len, h.kv_type, page.envelope.n_pos, h.n_kv_heads, h.head_dim, k_thd.ptr, kv_elems);
        if (kst != mk.MK_OK) return mapCStatus(kst);
        const vst = mk.mk_hybrid_kv_dequantize(al.v_bytes, al.kv_bytes_len, h.kv_type, page.envelope.n_pos, h.n_kv_heads, h.head_dim, v_thd.ptr, kv_elems);
        if (vst != mk.MK_OK) return mapCStatus(vst);

        const k_bhtd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
        errdefer allocator.free(k_bhtd);
        const v_bhtd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
        errdefer allocator.free(v_bhtd);
        try transposeThdToBhtdChecked(k_thd, k_bhtd, page.envelope.n_pos, h.n_kv_heads, h.head_dim);
        try transposeThdToBhtdChecked(v_thd, v_bhtd, page.envelope.n_pos, h.n_kv_heads, h.head_dim);

        kv_layers[i] = .{
            .layer_id = attn_ids.items[i],
            .is_global = true,
            .n_kv_heads = h.n_kv_heads,
            .n_tokens = page.envelope.n_pos,
            .head_dim = h.head_dim,
            .k_bhtd = k_bhtd,
            .v_bhtd = v_bhtd,
        };
        kv_built = i + 1;
    }

    const last_hidden = try dupeFiniteF32(allocator, page.last_hidden, page.last_hidden_len);
    errdefer allocator.free(last_hidden);

    return .{
        .allocator = allocator,
        .format = .chsp,
        .version = page.envelope.version,
        .n_tokens = page.envelope.n_pos,
        .pos_offset = 0,
        .captured_token_origin = 0,
        .sparse_swa_compacted = false,
        .page_crc32 = verified.crc32,
        .page_sha256 = verified.sha256_hex,
        .isolation_salt = salt,
        .cache_variant = security.variantFromIsolationSalt(&salt),
        .staged_sha256 = @splat('0'),
        .kv_layers = kv_layers,
        .recurrent_layers = rec_layers,
        .last_hidden_f32 = last_hidden,
        .chsp_rope_dim = h.rope_dim,
    };
}

fn dupeFiniteF32(allocator: std.mem.Allocator, ptr: ?[*]const f32, len: usize) HydrateError![]f32 {
    if (len == 0) return &.{};
    const src = ptr orelse return error.DecodeFailed;
    const out = allocator.alloc(f32, len) catch return error.OutOfMemory;
    errdefer allocator.free(out);
    for (0..len) |i| {
        const v = src[i];
        if (!std.math.isFinite(v)) return error.NonFiniteValue;
        out[i] = v;
    }
    return out;
}

fn mapCStatus(st: mk.mk_status_t) HydrateError {
    return switch (st) {
        mk.MK_ERR_BAD_MAGIC => error.UnknownMagic,
        mk.MK_ERR_NON_FINITE => error.NonFiniteValue,
        mk.MK_ERR_UNSUPPORTED => error.UnsupportedArchitecture,
        mk.MK_ERR_ALLOC => error.OutOfMemory,
        else => error.DecodeFailed,
    };
}

fn hashF32Slice(ctx: *mk.mk_sha256_ctx_t, vals: []const f32) void {
    var buf: [4]u8 = undefined;
    for (vals) |v| {
        std.mem.writeInt(u32, &buf, @bitCast(v), .little);
        mk.mk_sha256_update(ctx, &buf, 4);
    }
}

fn computeStagedDigest(s: *const StagedHydration) [64]u8 {
    var ctx: mk.mk_sha256_ctx_t = undefined;
    mk.mk_sha256_init(&ctx);
    for (s.kv_layers) |l| {
        hashF32Slice(&ctx, l.k_bhtd);
        hashF32Slice(&ctx, l.v_bhtd);
    }
    for (s.qsa_indexers) |q| {
        hashF32Slice(&ctx, q.ring_f32);
        hashF32Slice(&ctx, q.pooled_f32);
    }
    for (s.recurrent_layers) |r| {
        hashF32Slice(&ctx, r.conv_f32);
        hashF32Slice(&ctx, r.state_f32);
    }
    hashF32Slice(&ctx, s.ple_conv_f32);
    hashF32Slice(&ctx, s.last_h_nextn_f32);
    hashF32Slice(&ctx, s.last_hidden_f32);
    var digest: [32]u8 = undefined;
    mk.mk_sha256_final(&ctx, &digest);
    var hex_buf: [65]u8 = undefined;
    mk.mk_hex_encode(&digest, 32, &hex_buf);
    var out: [64]u8 = undefined;
    @memcpy(&out, hex_buf[0..64]);
    return out;
}

// ============================================================================
// Host-Side Canonical Wire Encoding / Extraction (`MKKV`, `MHSP`, `CHSP`)
// Delegates 100% of quantization, framing, and CRC/checksums to `mongrelkv.h`.
// ============================================================================

pub const MkkvQuantKind = enum {
    bf16,
    int8_g32,
    int4_g32,

    pub fn toC(self: MkkvQuantKind) mk.mk_mkkv_quant_t {
        return switch (self) {
            .bf16 => mk.MK_MKKV_QUANT_BF16,
            .int8_g32 => mk.MK_MKKV_QUANT_INT8_G32,
            .int4_g32 => mk.MK_MKKV_QUANT_INT4_G32,
        };
    }
};

pub const HybridRecurrentQuant = enum {
    fp32,
    int8_g32,
    bf16,

    pub fn toC(self: HybridRecurrentQuant) mk.mk_hybrid_recurrent_quant_t {
        return switch (self) {
            .fp32 => mk.MK_RECURRENT_FP32,
            .int8_g32 => mk.MK_RECURRENT_INT8_G32,
            .bf16 => mk.MK_RECURRENT_BF16,
        };
    }
};

pub const HybridKvType = enum(u8) {
    f16 = mk.MK_HYBRID_KV_F16,
    q8_0 = mk.MK_HYBRID_KV_Q8_0,
};

pub const MkkvExtractLayer = struct {
    layer_id: u16,
    head_dim: u16,
    is_global: bool,
    quant: MkkvQuantKind = .int4_g32,
    /// `[1, n_kv_heads, n_tokens, head_dim]` engine-order FP32 buffers.
    k_bhtd: []const f32,
    v_bhtd: []const f32,
};

pub fn encodeMkkvFromBhtd(
    allocator: std.mem.Allocator,
    version: u16,
    scope: mk.mk_mkkv_scope_t,
    page_quant: MkkvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
    layers: []const MkkvExtractLayer,
    strict_bolt_geometry: bool,
) HydrateError![]u8 {
    if (layers.len == 0 or n_tokens == 0 or n_kv_heads == 0) return error.GeometryMismatch;
    if (version != 1 and version != 2) return error.DecodeFailed;

    const c_layers = allocator.alloc(mk.mk_mkkv_layer_input_t, layers.len) catch return error.OutOfMemory;
    defer allocator.free(c_layers);
    const k_bufs = allocator.alloc([]f32, layers.len) catch return error.OutOfMemory;
    defer allocator.free(k_bufs);
    const v_bufs = allocator.alloc([]f32, layers.len) catch return error.OutOfMemory;
    defer allocator.free(v_bufs);
    var built: usize = 0;
    defer {
        for (0..built) |i| {
            allocator.free(k_bufs[i]);
            allocator.free(v_bufs[i]);
        }
    }

    for (layers, 0..) |l, i| {
        const elems = @as(usize, n_tokens) * @as(usize, n_kv_heads) * @as(usize, l.head_dim);
        k_bufs[i] = allocator.alloc(f32, elems) catch return error.OutOfMemory;
        v_bufs[i] = allocator.alloc(f32, elems) catch {
            allocator.free(k_bufs[i]);
            return error.OutOfMemory;
        };
        built = i + 1;
        try transposeBhtdToThdChecked(l.k_bhtd, k_bufs[i], n_tokens, n_kv_heads, l.head_dim);
        try transposeBhtdToThdChecked(l.v_bhtd, v_bufs[i], n_tokens, n_kv_heads, l.head_dim);
        c_layers[i] = .{
            .layer_id = l.layer_id,
            .head_dim = l.head_dim,
            .is_global = if (l.is_global) 1 else 0,
            .quant = if (version == 1) page_quant.toC() else l.quant.toC(),
            .k_f32 = k_bufs[i].ptr,
            .v_f32 = v_bufs[i].ptr,
        };
    }

    var raw_ptr: ?[*]u8 = null;
    var raw_len: usize = 0;
    const st = if (version == 1)
        mk.mk_mkkv_encode_v1(scope, page_quant.toC(), n_tokens, n_kv_heads, c_layers.ptr, layers.len, if (strict_bolt_geometry) 1 else 0, &raw_ptr, &raw_len)
    else
        mk.mk_mkkv_encode_v2(scope, n_tokens, n_kv_heads, c_layers.ptr, layers.len, if (strict_bolt_geometry) 1 else 0, &raw_ptr, &raw_len);
    if (st != mk.MK_OK) return mapCStatus(st);
    defer mk.mk_free(raw_ptr);

    const out = allocator.alloc(u8, raw_len) catch return error.OutOfMemory;
    if (raw_len > 0) @memcpy(out, raw_ptr.?[0..raw_len]);
    return out;
}

fn encodeHybridKvFromBhtd(
    allocator: std.mem.Allocator,
    bhtd: []const f32,
    n_tokens: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_type: HybridKvType,
) HydrateError![]u8 {
    const elems = @as(usize, n_tokens) * @as(usize, n_kv_heads) * @as(usize, head_dim);
    const thd = allocator.alloc(f32, elems) catch return error.OutOfMemory;
    defer allocator.free(thd);
    try transposeBhtdToThdChecked(bhtd, thd, n_tokens, n_kv_heads, head_dim);

    switch (kv_type) {
        .f16 => {
            const out = allocator.alloc(u8, elems * 2) catch return error.OutOfMemory;
            errdefer allocator.free(out);
            for (0..elems) |i| {
                var bits: u16 = 0;
                const st = mk.mk_f32_to_f16_finite(thd[i], &bits);
                if (st != mk.MK_OK) return mapCStatus(st);
                std.mem.writeInt(u16, out[i * 2 ..][0..2], bits, .little);
            }
            return out;
        },
        .q8_0 => {
            var q_ptr: ?[*]u8 = null;
            var q_len: usize = 0;
            const st = mk.mk_hybrid_kv_quantize_q8_0(thd.ptr, elems, &q_ptr, &q_len);
            if (st != mk.MK_OK) return mapCStatus(st);
            defer mk.mk_free(q_ptr);
            const out = allocator.alloc(u8, q_len) catch return error.OutOfMemory;
            if (q_len > 0) @memcpy(out, q_ptr.?[0..q_len]);
            return out;
        },
    }
}

pub const HybridEnvelopeMeta = struct {
    n_pos: u32,
    tmax: u32,
    model_fingerprint: [32]u8 = @splat(0),
    tokenizer_fingerprint: [32]u8 = @splat(0),
    adapter_fingerprint: [32]u8 = @splat(0),
    prefix_token_sha256: [32]u8 = @splat(0),
    recurrent_quant: HybridRecurrentQuant = .int8_g32,
    kv_type: HybridKvType = .f16,
};

pub const MhspExtractInput = struct {
    meta: HybridEnvelopeMeta,
    header: mk.mk_mhsp_header_t,
    kv_layers: []const StagedKvLayer,
    qsa_indexers: []const StagedQsaIndexer,
    recurrent_layers: []const StagedRecurrentLayer,
    mtp_kv: ?StagedKvLayer = null,
    ple_conv_f32: []const f32,
    tok_hist: []const i32,
    last_h_nextn_f32: []const f32,
};

/// Encode live Qwen4 hybrid state (QSA KV + indexer ring/pooled + GDN conv/state + PLE conv/tok_hist + optional MTP)
/// into canonical `MHSP` v1 (`fp32`) or v2 (`int8_g32` `rec8` / `bf16`) wire bytes via `mk_mhsp_encode`.
pub fn encodeMhspFromHost(allocator: std.mem.Allocator, input: MhspExtractInput) HydrateError![]u8 {
    if (input.header.enable_thinking != 0) return error.UnsupportedArchitecture;
    const mtp_count: usize = if (input.mtp_kv != null) 1 else 0;
    const total_rows = input.kv_layers.len + input.recurrent_layers.len + mtp_count;
    if (total_rows == 0) return error.GeometryMismatch;

    var c_page: mk.mk_mhsp_page_t = std.mem.zeroes(mk.mk_mhsp_page_t);
    c_page.envelope.magic = .{ 'M', 'H', 'S', 'P' };
    c_page.envelope.version = if (input.meta.recurrent_quant == .fp32) mk.MK_HYBRID_VERSION_V1 else mk.MK_HYBRID_VERSION_V2;
    c_page.envelope.flags = switch (input.meta.recurrent_quant) {
        .fp32 => 0,
        .int8_g32 => mk.MK_HYBRID_FLAG_RECURRENT_INT8_G32,
        .bf16 => mk.MK_HYBRID_FLAG_RECURRENT_BF16,
    };
    c_page.envelope.n_pos = input.meta.n_pos;
    c_page.envelope.tmax = input.meta.tmax;
    c_page.envelope.model_fingerprint = input.meta.model_fingerprint;
    c_page.envelope.tokenizer_fingerprint = input.meta.tokenizer_fingerprint;
    c_page.envelope.adapter_fingerprint = input.meta.adapter_fingerprint;
    c_page.envelope.prefix_token_sha256 = input.meta.prefix_token_sha256;
    c_page.envelope.recurrent_quant = input.meta.recurrent_quant.toC();
    c_page.header = input.header;
    c_page.header.kv_type = @intFromEnum(input.meta.kv_type);
    c_page.header.has_mtp = @intCast(mtp_count);

    const c_layers = allocator.alloc(mk.mk_mhsp_layer_t, total_rows) catch return error.OutOfMemory;
    defer allocator.free(c_layers);
    @memset(c_layers, std.mem.zeroes(mk.mk_mhsp_layer_t));

    // Keep track of owned encoded K/V byte buffers so they are freed after `mk_mhsp_encode`.
    var owned_bufs: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_bufs.items) |b| allocator.free(b);
        owned_bufs.deinit(allocator);
    }

    // Build rows in ascending layer_id order (merging QSA + GDN).
    var row_idx: usize = 0;
    for (input.kv_layers) |kv| {
        const kb = try encodeHybridKvFromBhtd(allocator, kv.k_bhtd, input.meta.n_pos, input.header.n_kv_heads, input.header.head_dim, input.meta.kv_type);
        owned_bufs.append(allocator, kb) catch {
            allocator.free(kb);
            return error.OutOfMemory;
        };
        const vb = try encodeHybridKvFromBhtd(allocator, kv.v_bhtd, input.meta.n_pos, input.header.n_kv_heads, input.header.head_dim, input.meta.kv_type);
        owned_bufs.append(allocator, vb) catch {
            allocator.free(vb);
            return error.OutOfMemory;
        };
        var presence: u8 = mk.MK_MHSP_PRESENCE_KV;
        var pool_stride: u32 = input.header.idx_kpool;
        var n_pool: u32 = 0;
        var ring_ptr: ?[*]f32 = null;
        var ring_len: usize = 0;
        var pooled_ptr: ?[*]f32 = null;
        var pooled_len: usize = 0;
        for (input.qsa_indexers) |q| {
            if (q.layer_id == kv.layer_id) {
                presence |= mk.MK_MHSP_PRESENCE_INDEXER;
                pool_stride = q.pool_stride;
                n_pool = q.n_pool;
                ring_ptr = if (q.ring_f32.len > 0) @constCast(q.ring_f32.ptr) else null;
                ring_len = q.ring_f32.len;
                pooled_ptr = if (q.pooled_f32.len > 0) @constCast(q.pooled_f32.ptr) else null;
                pooled_len = q.pooled_f32.len;
                break;
            }
        }
        c_layers[row_idx] = .{
            .row = .{
                .layer_id = @intCast(kv.layer_id),
                .layer_type = mk.MK_MHSP_LAYER_TYPE_QSA,
                .presence = presence,
                .pool_stride = pool_stride,
                .n_pool = n_pool,
                .reserved = 0,
            },
            .k_bytes = kb.ptr,
            .v_bytes = vb.ptr,
            .kv_bytes_len = kb.len,
            .indexer_ring = ring_ptr,
            .indexer_ring_len = ring_len,
            .indexer_pooled_keys = pooled_ptr,
            .indexer_pooled_len = pooled_len,
            .gdn_conv_state = null,
            .gdn_conv_len = 0,
            .gdn_state = null,
            .gdn_state_len = 0,
        };
        row_idx += 1;
    }
    const gdn_pool_stride: u32 = if (input.header.idx_kpool > 0) input.header.idx_kpool else 1;
    const gdn_n_pool: u32 = input.meta.n_pos / gdn_pool_stride;
    for (input.recurrent_layers) |rec| {
        c_layers[row_idx] = .{
            .row = .{
                .layer_id = @intCast(rec.layer_id),
                .layer_type = mk.MK_MHSP_LAYER_TYPE_GDN,
                .presence = mk.MK_MHSP_PRESENCE_GDN | mk.MK_MHSP_PRESENCE_CONV,
                .pool_stride = gdn_pool_stride,
                .n_pool = gdn_n_pool,
                .reserved = 0,
            },
            .k_bytes = null,
            .v_bytes = null,
            .kv_bytes_len = 0,
            .indexer_ring = null,
            .indexer_ring_len = 0,
            .indexer_pooled_keys = null,
            .indexer_pooled_len = 0,
            .gdn_conv_state = if (rec.conv_f32.len > 0) @constCast(rec.conv_f32.ptr) else null,
            .gdn_conv_len = rec.conv_f32.len,
            .gdn_state = if (rec.state_f32.len > 0) @constCast(rec.state_f32.ptr) else null,
            .gdn_state_len = rec.state_f32.len,
        };
        row_idx += 1;
    }

    // Sort non-MTP rows by ascending `layer_id`, then append MTP row last if present.
    std.mem.sort(mk.mk_mhsp_layer_t, c_layers[0..row_idx], {}, struct {
        fn lessThan(_: void, a: mk.mk_mhsp_layer_t, b: mk.mk_mhsp_layer_t) bool {
            return a.row.layer_id < b.row.layer_id;
        }
    }.lessThan);

    if (input.mtp_kv) |mtp| {
        const kb = try encodeHybridKvFromBhtd(allocator, mtp.k_bhtd, input.meta.n_pos, input.header.n_kv_heads, input.header.head_dim, input.meta.kv_type);
        owned_bufs.append(allocator, kb) catch {
            allocator.free(kb);
            return error.OutOfMemory;
        };
        const vb = try encodeHybridKvFromBhtd(allocator, mtp.v_bhtd, input.meta.n_pos, input.header.n_kv_heads, input.header.head_dim, input.meta.kv_type);
        owned_bufs.append(allocator, vb) catch {
            allocator.free(vb);
            return error.OutOfMemory;
        };
        c_layers[row_idx] = .{
            .row = .{
                .layer_id = @intCast(input.header.n_layers),
                .layer_type = mk.MK_MHSP_LAYER_TYPE_MTP,
                .presence = mk.MK_MHSP_PRESENCE_KV,
                .pool_stride = gdn_pool_stride,
                .n_pool = gdn_n_pool,
                .reserved = 0,
            },
            .k_bytes = kb.ptr,
            .v_bytes = vb.ptr,
            .kv_bytes_len = kb.len,
            .indexer_ring = null,
            .indexer_ring_len = 0,
            .indexer_pooled_keys = null,
            .indexer_pooled_len = 0,
            .gdn_conv_state = null,
            .gdn_conv_len = 0,
            .gdn_state = null,
            .gdn_state_len = 0,
        };
        row_idx += 1;
    }

    c_page.layers = c_layers.ptr;
    c_page.n_layer_rows = c_layers.len;
    c_page.ple_conv = if (input.ple_conv_f32.len > 0) @constCast(input.ple_conv_f32.ptr) else null;
    c_page.ple_conv_len = input.ple_conv_f32.len;
    c_page.tok_hist = if (input.tok_hist.len > 0) @constCast(input.tok_hist.ptr) else null;
    c_page.tok_hist_len = input.tok_hist.len;
    c_page.last_h_nextn = if (input.last_h_nextn_f32.len > 0) @constCast(input.last_h_nextn_f32.ptr) else null;
    c_page.last_h_nextn_len = input.last_h_nextn_f32.len;

    var raw_ptr: ?[*]u8 = null;
    var raw_len: usize = 0;
    const st = mk.mk_mhsp_encode(&c_page, input.meta.recurrent_quant.toC(), &raw_ptr, &raw_len);
    if (st != mk.MK_OK) return mapCStatus(st);
    defer mk.mk_free(raw_ptr);

    const out = allocator.alloc(u8, raw_len) catch return error.OutOfMemory;
    if (raw_len > 0) @memcpy(out, raw_ptr.?[0..raw_len]);
    return out;
}

pub const ChspExtractInput = struct {
    meta: HybridEnvelopeMeta,
    header: mk.mk_chsp_header_t,
    position_contract: []const u8,
    layer_pattern: []const u8,
    recurrent_layers: []const StagedRecurrentLayer,
    kv_layers: []const StagedKvLayer,
    last_hidden_f32: []const f32,
};

/// Encode live Cascade 3 / Nemotron-H hybrid state (Mamba-2 conv/SSM + NoPE attention KV + last_hidden)
/// into canonical `CHSP` v1 (`fp32`) or v2 (`int8_g32` `rec8` / `bf16`) wire bytes via `mk_chsp_encode`.
pub fn encodeChspFromHost(allocator: std.mem.Allocator, input: ChspExtractInput) HydrateError![]u8 {
    var c_page: mk.mk_chsp_page_t = std.mem.zeroes(mk.mk_chsp_page_t);
    c_page.envelope.magic = .{ 'C', 'H', 'S', 'P' };
    c_page.envelope.version = if (input.meta.recurrent_quant == .fp32) mk.MK_HYBRID_VERSION_V1 else mk.MK_HYBRID_VERSION_V2;
    c_page.envelope.flags = switch (input.meta.recurrent_quant) {
        .fp32 => 0,
        .int8_g32 => mk.MK_HYBRID_FLAG_RECURRENT_INT8_G32,
        .bf16 => mk.MK_HYBRID_FLAG_RECURRENT_BF16,
    };
    c_page.envelope.n_pos = input.meta.n_pos;
    c_page.envelope.tmax = input.meta.tmax;
    c_page.envelope.model_fingerprint = input.meta.model_fingerprint;
    c_page.envelope.tokenizer_fingerprint = input.meta.tokenizer_fingerprint;
    c_page.envelope.adapter_fingerprint = input.meta.adapter_fingerprint;
    c_page.envelope.prefix_token_sha256 = input.meta.prefix_token_sha256;
    c_page.envelope.recurrent_quant = input.meta.recurrent_quant.toC();
    c_page.header = input.header;
    c_page.header.kv_type = @intFromEnum(input.meta.kv_type);
    c_page.header.position_contract = if (input.position_contract.len > 0) @constCast(input.position_contract.ptr) else null;
    c_page.header.position_contract_len = @intCast(input.position_contract.len);
    c_page.header.layer_pattern = if (input.layer_pattern.len > 0) @constCast(input.layer_pattern.ptr) else null;
    c_page.header.layer_pattern_len = @intCast(input.layer_pattern.len);

    const mamba_layers = allocator.alloc(mk.mk_chsp_mamba_layer_t, input.recurrent_layers.len) catch return error.OutOfMemory;
    defer allocator.free(mamba_layers);
    for (input.recurrent_layers, 0..) |r, i| {
        mamba_layers[i] = .{
            .conv_state = if (r.conv_f32.len > 0) @constCast(r.conv_f32.ptr) else null,
            .conv_len = r.conv_f32.len,
            .ssm_state = if (r.state_f32.len > 0) @constCast(r.state_f32.ptr) else null,
            .ssm_len = r.state_f32.len,
        };
    }

    var owned_bufs: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_bufs.items) |b| allocator.free(b);
        owned_bufs.deinit(allocator);
    }
    const attn_layers = allocator.alloc(mk.mk_chsp_attn_layer_t, input.kv_layers.len) catch return error.OutOfMemory;
    defer allocator.free(attn_layers);
    for (input.kv_layers, 0..) |kv, i| {
        const kb = try encodeHybridKvFromBhtd(allocator, kv.k_bhtd, input.meta.n_pos, input.header.n_kv_heads, input.header.head_dim, input.meta.kv_type);
        owned_bufs.append(allocator, kb) catch {
            allocator.free(kb);
            return error.OutOfMemory;
        };
        const vb = try encodeHybridKvFromBhtd(allocator, kv.v_bhtd, input.meta.n_pos, input.header.n_kv_heads, input.header.head_dim, input.meta.kv_type);
        owned_bufs.append(allocator, vb) catch {
            allocator.free(vb);
            return error.OutOfMemory;
        };
        attn_layers[i] = .{
            .k_bytes = kb.ptr,
            .v_bytes = vb.ptr,
            .kv_bytes_len = kb.len,
        };
    }

    c_page.mamba_layers = if (mamba_layers.len > 0) mamba_layers.ptr else null;
    c_page.n_mamba_layers = mamba_layers.len;
    c_page.attn_layers = if (attn_layers.len > 0) attn_layers.ptr else null;
    c_page.n_attn_layers = attn_layers.len;
    c_page.last_hidden = if (input.last_hidden_f32.len > 0) @constCast(input.last_hidden_f32.ptr) else null;
    c_page.last_hidden_len = input.last_hidden_f32.len;

    var raw_ptr: ?[*]u8 = null;
    var raw_len: usize = 0;
    const st = mk.mk_chsp_encode(&c_page, input.meta.recurrent_quant.toC(), &raw_ptr, &raw_len);
    if (st != mk.MK_OK) return mapCStatus(st);
    defer mk.mk_free(raw_ptr);

    const out = allocator.alloc(u8, raw_len) catch return error.OutOfMemory;
    if (raw_len > 0) @memcpy(out, raw_ptr.?[0..raw_len]);
    return out;
}
