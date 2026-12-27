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
    hidden_size: u32 = 0,
    vocab_size: u32 = 0,
    max_context: u32 = 0,
    n_kv_heads: u32 = 0,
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
        return .{
            .kind = if (is_global) .full else .sliding,
            .head_dim = hd,
            .n_kv_heads = self.n_kv_heads,
            .rope_dim = rdim,
            .rope_base = if (is_global) self.rope_theta else self.rope_local_base,
            .rope_style = if (is_global and self.rope_proportional) .proportional else .neox,
            .freq_scale = self.freq_scale,
            .has_k_norm_after_rope = self.has_k_norm_after_rope,
            .yarn_ext_factor = self.yarn_ext_factor,
        };
    }
};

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

/// Apply canonical FP64-accumulated RoPE rebasing to `[n_vecs, head_dim]` keys via `mk_rope_rebase_keys_f32`.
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
    };
    const st = mk.mk_rope_rebase_keys_f32(if (keys.len == 0) null else keys.ptr, n_vecs, delta_pos, &params);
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

fn stageMkkv(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
    salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
) HydrateError!StagedHydration {
    var page: mk.mk_mkkv_page_t = undefined;
    const st = mk.mk_mkkv_parse(
        verified.bytes.ptr,
        verified.bytes.len,
        if (opts.strict_bolt_geometry) 1 else 0,
        &page,
    );
    if (st != mk.MK_OK) return mapCStatus(st);
    defer mk.mk_mkkv_page_free(&page);

    if (geo.num_hidden_layers == 0 or geo.n_kv_heads == 0) return error.GeometryMismatch;
    if (page.n_kv_heads != geo.n_kv_heads) return error.GeometryMismatch;
    const end_pos = std.math.add(u64, opts.pos_offset, page.n_tokens) catch return error.ContextOverflow;
    if (geo.max_context > 0 and end_pos >= geo.max_context) return error.ContextOverflow;

    const delta_pos: i64 = @as(i64, opts.pos_offset) - @as(i64, verified.captured_token_origin);
    const n_layers: usize = page.n_layers;
    var has_local = false;
    for (0..n_layers) |i| {
        const lv = page.layers[i];
        if (lv.layer_id >= geo.num_hidden_layers) return error.GeometryMismatch;
        const lspec = geo.layerSpec(lv.layer_id);
        if (lspec.kind == .gdn or lspec.kind == .mamba2 or lspec.kind == .other) return error.UnsupportedArchitecture;
        if (lv.is_global == 0) has_local = true;
        if (lv.is_global != 0 and lspec.kind == .sliding) return error.GeometryMismatch;
        if (lspec.head_dim > 0 and lv.head_dim != lspec.head_dim) return error.GeometryMismatch;
    }
    // `spec/MKKV-v2.md` §6: non-zero delta_pos MUST fail closed on pages containing local SWA layers.
    if (delta_pos != 0 and has_local) return error.UnsupportedRopeRebase;
    if (opts.pos_offset > 0 and has_local) return error.UnsupportedPosOffset;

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
    // Fail closed on any architecture other than Qwen4 hybrid (`MHSP`).
    if (geo.arch != .qwen4_hybrid) return error.UnsupportedArchitecture;
    if (opts.pos_offset != 0 or verified.captured_token_origin != 0) return error.UnsupportedPosOffset;

    var page: mk.mk_mhsp_page_t = undefined;
    const st = mk.mk_mhsp_decode(verified.bytes.ptr, verified.bytes.len, &page);
    if (st != mk.MK_OK) return mapCStatus(st);
    defer mk.mk_mhsp_page_free(&page);

    try verifyHybridEnvelopeFingerprints(&page.envelope, opts);

    const h = page.header;
    if (geo.num_hidden_layers > 0 and h.n_layers != geo.num_hidden_layers) return error.GeometryMismatch;
    if (geo.hidden_size > 0 and h.hidden != geo.hidden_size) return error.GeometryMismatch;
    if (geo.n_kv_heads > 0 and h.n_kv_heads != geo.n_kv_heads) return error.GeometryMismatch;
    if (geo.head_dim > 0 and h.head_dim != geo.head_dim) return error.GeometryMismatch;
    if (geo.gdn_nk > 0 and h.gdn_nk != geo.gdn_nk) return error.GeometryMismatch;
    if (geo.gdn_nv > 0 and h.gdn_nv != geo.gdn_nv) return error.GeometryMismatch;
    if (geo.gdn_dk > 0 and h.gdn_dk != geo.gdn_dk) return error.GeometryMismatch;
    if (geo.gdn_dv > 0 and h.gdn_dv != geo.gdn_dv) return error.GeometryMismatch;
    if (geo.gdn_dconv > 0 and h.gdn_dconv != geo.gdn_dconv) return error.GeometryMismatch;
    if (geo.max_context > 0 and page.envelope.n_pos >= geo.max_context) return error.ContextOverflow;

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
        @memcpy(buf, page.tok_hist[0..page.tok_hist_len]);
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
