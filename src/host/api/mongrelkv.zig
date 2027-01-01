//! Host-side CLI launch plumbing (`--enable-mongrel-kv-dir`) and HTTP handler entry
//! point delegating fail-closed validation and staging to `sdk/mongrelkv/request.zig`.

const std = @import("std");
const log = @import("../../sdk/util/log.zig");
const keyfile = @import("../keyfile.zig");
const mongrelkv = @import("../../sdk/mongrelkv/root.zig");
const mongrelkv_shared = @import("../../sdk/mongrelkv_shared.zig");
const model_mod = @import("../../sdk/config/model.zig");
const Conn = @import("../http/conn.zig").Conn;
const http_server = @import("../http/server.zig");
const LoadedModel = @import("../registry/registry.zig").LoadedModel;

pub const LaunchConfig = mongrelkv.LaunchConfig;
pub const Rejection = mongrelkv.Rejection;
pub const PreparedRequest = mongrelkv.PreparedRequest;

pub const LaunchError = error{
    MongrelKvInvalidDir,
    MongrelKvHmacKeyRefused,
    MongrelKvInvalidHexDigest,
    OutOfMemory,
};

pub const LaunchFlags = struct {
    dirs: []const []const u8 = &.{},
    hmac_key_file: ?[]const u8 = null,
    system_prompt_sha256: ?[]const u8 = null,
    base_fingerprint: ?[]const u8 = null,
    allow_inline: bool = false,
};

/// Resolve `--enable-mongrel-kv-dir` and companion security flags at launch.
/// Returns `null` when disabled (zero overhead on standard serving paths).
pub fn launch(gpa: std.mem.Allocator, flags: LaunchFlags) LaunchError!?LaunchConfig {
    const any_set = flags.dirs.len > 0 or flags.hmac_key_file != null or
        flags.system_prompt_sha256 != null or flags.base_fingerprint != null or flags.allow_inline;
    if (!any_set) return null;

    var cfg: LaunchConfig = .{
        .arena = .init(gpa),
        .allow_inline_pages = flags.allow_inline,
    };
    errdefer cfg.deinit();
    const a = cfg.arena.allocator();

    if (flags.dirs.len > 0) {
        const duped = try a.alloc([]const u8, flags.dirs.len);
        for (flags.dirs, 0..) |d, i| {
            if (d.len == 0 or std.mem.indexOfScalar(u8, d, 0) != null) {
                log.err("[mongrelkv] --enable-mongrel-kv-dir path must be non-empty without NUL bytes\n", .{});
                return error.MongrelKvInvalidDir;
            }
            duped[i] = try a.dupe(u8, d);
        }
        cfg.allowed_dirs = duped;
    }

    if (flags.hmac_key_file) |kf| {
        const key = keyfile.readTrimmedKey(a, kf) catch |e| {
            log.err("[mongrelkv] --mongrel-kv-hmac-key-file {s} refused: {s}\n", .{ kf, keyfile.reason(e) });
            return error.MongrelKvHmacKeyRefused;
        };
        if (key.len == 0) {
            log.err("[mongrelkv] --mongrel-kv-hmac-key-file must not be empty\n", .{});
            return error.MongrelKvHmacKeyRefused;
        }
        cfg.hmac_key = key;
    }

    if (flags.system_prompt_sha256) |s| {
        const norm = mongrelkv.security.normalizeHex64(s) catch {
            log.err("[mongrelkv] --mongrel-kv-system-prompt-sha256 must be 64 hex chars\n", .{});
            return error.MongrelKvInvalidHexDigest;
        };
        cfg.expected_system_prompt_sha256 = try a.dupe(u8, &norm);
    }

    if (flags.base_fingerprint) |b| {
        const norm = mongrelkv.security.normalizeHex64(b) catch {
            log.err("[mongrelkv] --mongrel-kv-base-fingerprint must be 64 hex chars\n", .{});
            return error.MongrelKvInvalidHexDigest;
        };
        cfg.expected_base_fingerprint = try a.dupe(u8, &norm);
    }

    log.info(
        "[mongrelkv] enabled: {d} allowed dir(s), inline={}, hmac={}\n",
        .{ cfg.allowed_dirs.len, cfg.allow_inline_pages, cfg.hmac_key != null },
    );
    return cfg;
}

/// Server-side chokepoint called by OpenAI chat/completions, Anthropic messages, and Responses handlers.
/// Validates and stages a MongrelKV page onto `conn.mongrel_kv`; returns a 400 `Rejection` on any failure.
pub fn forRequest(
    allocator: std.mem.Allocator,
    conn: *Conn,
    root: std.json.ObjectMap,
    lm: *const LoadedModel,
    has_media: bool,
) ?Rejection {
    return forRequestInternal(allocator, conn, root, lm, has_media, false);
}

/// Server-side chokepoint for `/v1/completions` (unconditionally rejects `system_prompt_sha256` bindings).
pub fn forCompletionsRequest(
    allocator: std.mem.Allocator,
    conn: *Conn,
    root: std.json.ObjectMap,
    lm: *const LoadedModel,
    has_media: bool,
) ?Rejection {
    return forRequestInternal(allocator, conn, root, lm, has_media, true);
}

fn forRequestInternal(
    allocator: std.mem.Allocator,
    conn: *Conn,
    root: std.json.ObjectMap,
    lm: *const LoadedModel,
    has_media: bool,
    is_completions: bool,
) ?Rejection {
    conn.clearMongrelKv();
    // True zero-overhead fast path: standard non-MongrelKV requests return immediately
    // before touching `lm.config` or building per-layer geometry.
    if (!mongrelkv.request.hasAnyField(root)) return null;
    const cfg = lm.config orelse return .{ .msg = "Model configuration unavailable for MongrelKV hydration" };
    var layer_buf: [128]mongrelkv.LayerSpec = undefined;
    const geo = geometryFromConfig(cfg, &layer_buf) catch {
        return .{ .msg = "Loaded model layer count exceeds MongrelKV geometry capacity (128 layers)" };
    };
    const launch_cfg: ?*const LaunchConfig = if (http_server.g_mongrel_kv) |*c| c else null;

    const ProbeCtx = struct {
        registry: *mongrelkv.HydratedResidencyRegistry,
        model_ptr: usize,
        kv_dtype_id: u32,
        ssm_dtype_mhsp: u32,
        ssm_dtype_other: u32,

        fn makeKey(self: *const @This(), target: *const mongrelkv.HydratedProbeTarget) mongrelkv.HydratedResidencyKey {
            return .{
                .model_ptr = self.model_ptr,
                .isolation_salt = target.isolation_salt,
                .page_sha256 = target.page_sha256,
                .page_crc32 = target.page_crc32,
                .pos_offset = target.pos_offset,
                .captured_token_origin = target.captured_token_origin,
                .kv_dtype_id = self.kv_dtype_id,
                .ssm_dtype_id = if (target.format == .mhsp) self.ssm_dtype_mhsp else self.ssm_dtype_other,
            };
        }

        fn isResident(raw: *const anyopaque, target: *const mongrelkv.HydratedProbeTarget) bool {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const key = self.makeKey(target);
            return self.registry.contains(&key);
        }

        fn releaseLease(raw_reg: *anyopaque, key: *const mongrelkv.HydratedResidencyKey, generation: u64) void {
            const reg: *mongrelkv.HydratedResidencyRegistry = @ptrCast(@alignCast(raw_reg));
            reg.releasePin(key, generation);
        }

        fn acquireLease(raw: *const anyopaque, target: *const mongrelkv.HydratedProbeTarget) ?mongrelkv.HydratedResidencyLease {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const key = self.makeKey(target);
            const gen = self.registry.tryPin(&key) orelse return null;
            return .{
                .ctx = self.registry,
                .release_fn = releaseLease,
                .key = key,
                .generation = gen,
            };
        }
    };
    const probe_ctx: ProbeCtx = .{
        .registry = mongrelkv_shared.hydratedRegistry(),
        .model_ptr = if (lm.transformer) |x| @intFromPtr(x) else 0,
        .kv_dtype_id = @intCast(@intFromEnum(cfg.actDtype())),
        .ssm_dtype_mhsp = @intCast(@intFromEnum(cfg.ssmStateDtype())),
        .ssm_dtype_other = @intCast(@intFromEnum(@as(@TypeOf(cfg.actDtype()), .float32))),
    };
    const probe: ?mongrelkv.HydratedResidencyProbe = if (lm.transformer != null) .{
        .ctx = &probe_ctx,
        .is_resident_fn = ProbeCtx.isResident,
        .acquire_lease_fn = ProbeCtx.acquireLease,
    } else null;

    var prep: ?*PreparedRequest = null;
    if (mongrelkv.request.prepareForRequestWithCacheAndProbe(
        mongrelkv_shared.admissionCache(),
        allocator,
        root,
        launch_cfg,
        &geo,
        lm.path,
        lm.engineBacked(),
        has_media,
        is_completions,
        probe,
        &prep,
    )) |rej| {
        return rej;
    }
    if (prep) |p| {
        conn.mongrel_kv = p;
    }
    return null;
}

/// Reject multimodal payloads paired with a non-zero MongrelKV RoPE offset/origin or hybrid page before slot admission.
pub fn rejectMultimodalWithOffset(conn: *Conn, has_media: bool) ?Rejection {
    if (!has_media) return null;
    if (conn.mongrel_kv) |p| {
        if (p.staged.format != .mkkv) {
            conn.clearMongrelKv();
            return .{ .msg = "Hybrid MHSP/CHSP state pages are not supported with multimodal inputs" };
        }
        if (p.staged.pos_offset > 0 or p.staged.captured_token_origin > 0) {
            conn.clearMongrelKv();
            return .{ .msg = "Non-zero 'mongrel_kv_pos_offset' or 'captured_token_origin' is not supported with multimodal inputs" };
        }
    }
    return null;
}

/// Leading-comma JSON fragment for `GET /props` reporting dynamic MongrelKV + Hybrid capabilities.
pub fn propsJson(
    allocator: std.mem.Allocator,
    cfg: *const model_mod.ModelConfig,
    is_embedded_engine: bool,
    launch_cfg: ?*const LaunchConfig,
) ![]u8 {
    const enabled = launch_cfg != null and !is_embedded_engine;
    const allow_inline = if (launch_cfg) |lc| lc.allow_inline_pages else false;
    const hmac_required = if (launch_cfg) |lc| lc.hmac_key != null else false;
    var layer_buf: [128]mongrelkv.LayerSpec = undefined;
    const geo = geometryFromConfig(cfg, &layer_buf) catch {
        return std.fmt.allocPrint(
            allocator,
            ",\"mongrel_kv\":{{\"enabled\":{},\"arch\":\"unsupported_layer_count\",\"supports_mkkv\":false,\"supports_mhsp\":false,\"supports_chsp\":false,\"supports_inject\":false,\"supports_extract\":false,\"allow_inline\":{},\"hmac_required\":{}}}",
            .{ enabled, allow_inline, hmac_required },
        );
    };
    const caps = mongrelkv.describeCapabilities(&geo);
    return std.fmt.allocPrint(
        allocator,
        ",\"mongrel_kv\":{{\"enabled\":{},\"arch\":\"{s}\",\"supports_mkkv\":{},\"supports_mhsp\":{},\"supports_chsp\":{},\"supports_inject\":{},\"supports_extract\":{},\"concrete_layers\":{d},\"global_attn_layers\":{d},\"sliding_attn_layers\":{d},\"gdn_layers\":{d},\"mamba2_layers\":{d},\"allow_inline\":{},\"hmac_required\":{}}}",
        .{
            enabled,
            @tagName(caps.arch),
            !is_embedded_engine and caps.supports_mkkv,
            !is_embedded_engine and caps.supports_mhsp,
            !is_embedded_engine and caps.supports_chsp,
            !is_embedded_engine and caps.supports_inject,
            !is_embedded_engine and caps.supports_extract,
            caps.concrete_layers,
            caps.global_attn_layers,
            caps.sliding_attn_layers,
            caps.gdn_layers,
            caps.mamba2_layers,
            allow_inline,
            hmac_required,
        },
    );
}

pub fn geometryFromConfig(cfg: *const model_mod.ModelConfig, layer_buf: *[128]mongrelkv.LayerSpec) error{TooManyLayers}!mongrelkv.ModelGeometry {
    if (cfg.num_hidden_layers > layer_buf.len) return error.TooManyLayers;
    const n_layers: usize = @intCast(cfg.num_hidden_layers);
    const has_unsupported_kv = cfg.mla_kv_lora_rank > 0 or
        cfg.dsa_kv_lora_rank > 0 or
        (cfg.v_head_dim > 0 and cfg.v_head_dim != cfg.head_dim) or
        cfg.dist_span != null or
        cfg.dist_shard != null;
    const arch: mongrelkv.ArchFamily = if (has_unsupported_kv)
        .other
    else if (cfg.isQwen4())
        .qwen4_hybrid
    else if (std.mem.eql(u8, cfg.model_type, "nemotron_h") or
        std.mem.eql(u8, cfg.model_type, "nemotron_h_puzzle") or
        std.mem.eql(u8, cfg.model_type, "nemotron_h_omni"))
        .nemotron_h_cascade
    else if (cfg.has_hybrid_layers or cfg.full_attention_interval > 0)
        .other
    else
        .standard_or_gemma;

    const yarn_ext: f64 = if (cfg.rope_yarn and cfg.yarn_factor > 1.0) @as(f64, cfg.yarn_factor) else 0.0;
    const freq_scale: f64 = if (cfg.rope_scaling_factor > 0.0) 1.0 / @as(f64, cfg.rope_scaling_factor) else 1.0;

    for (0..n_layers) |i| {
        const li: u32 = @intCast(i);
        const kind: @FieldType(mongrelkv.LayerSpec, "kind") = if (arch == .nemotron_h_cascade)
            switch (cfg.layer_block_types[i]) {
                .mamba2 => .mamba2,
                .attention => .full,
                else => .other,
            }
        else if (arch == .qwen4_hybrid)
            if (cfg.isLinearLayer(li)) .gdn else .full
        else if (cfg.has_hybrid_layers)
            switch (cfg.layer_block_types[i]) {
                .attention => if (cfg.isGlobalLayer(li)) .full else .sliding,
                .mamba2 => .mamba2,
                else => .other,
            }
        else if (cfg.isGlobalLayer(li))
            .full
        else
            .sliding;

        const is_global = kind == .full;
        const hd: u32 = cfg.layerHeadDim(li);
        const is_nope = arch == .nemotron_h_cascade or cfg.layer_no_rope[i];
        const partial: f32 = if (is_global) cfg.partial_rotary_factor_global else cfg.partial_rotary_factor;
        const rdim: u32 = if (is_nope)
            0
        else
            @intFromFloat(@round(@as(f64, @floatFromInt(hd)) * @as(f64, partial)));

        const style: mongrelkv.RopeStyle = if (is_nope or rdim == 0)
            .none
        else if (is_global and cfg.rope_proportional)
            .proportional
        else if (cfg.rope_interleaved_pairs)
            .norm
        else
            .neox;

        layer_buf[i] = .{
            .kind = kind,
            .head_dim = hd,
            .n_kv_heads = cfg.layerKVHeads(li),
            .rope_dim = rdim,
            .rope_base = if (is_global) @as(f64, cfg.rope_theta) else @as(f64, cfg.rope_local_base_freq),
            .rope_style = style,
            .freq_scale = freq_scale,
            .has_k_norm_after_rope = false,
            .yarn_ext_factor = if (is_global or cfg.isQwen4()) yarn_ext else 0.0,
        };
    }

    return .{
        .arch = arch,
        .model_type = cfg.model_type,
        .num_hidden_layers = cfg.num_hidden_layers,
        .num_kv_shared_layers = cfg.num_kv_shared_layers,
        .is_looped = false,
        .hidden_size = cfg.hidden_size,
        .vocab_size = cfg.vocab_size,
        .max_context = cfg.max_position_embeddings,
        .n_kv_heads = cfg.num_key_value_heads,
        .head_dim = cfg.head_dim,
        .global_head_dim = cfg.global_head_dim,
        .has_sliding_window = cfg.has_sliding_window,
        .sliding_window = cfg.sliding_window,
        .sliding_window_pattern = cfg.sliding_window_pattern,
        .rope_proportional = cfg.rope_proportional,
        .rope_theta = @as(f64, cfg.rope_theta),
        .rope_local_base = @as(f64, cfg.rope_local_base_freq),
        .partial_rotary_factor_global = @as(f64, cfg.partial_rotary_factor_global),
        .freq_scale = freq_scale,
        .has_k_norm_after_rope = false,
        .yarn_ext_factor = yarn_ext,
        .layers = layer_buf[0..n_layers],
        .gdn_nk = cfg.linear_num_key_heads,
        .gdn_nv = cfg.linear_num_value_heads,
        .gdn_dk = cfg.linear_key_head_dim,
        .gdn_dv = cfg.linear_value_head_dim,
        .gdn_dconv = cfg.linear_conv_kernel_dim,
        .ple_index = if (cfg.ple_layer_idx >= 0) @intCast(cfg.ple_layer_idx) else 0,
        .ple_conv_k = cfg.ple_conv_kernel,
        .ple_ngram = cfg.ngram_size,
        .hc = cfg.hc_count,
        .idx_hd = cfg.indexer_head_dim,
        .ssm_conv_kernel = cfg.mamba_conv_kernel,
        .ssm_inner_size = cfg.mamba_num_heads * cfg.mamba_head_dim,
        .ssm_n_groups = cfg.mamba_n_groups,
        .ssm_state_size = cfg.ssm_state_size,
        .ssm_n_heads = cfg.mamba_num_heads,
        .ssm_head_dim = cfg.mamba_head_dim,
    };
}
