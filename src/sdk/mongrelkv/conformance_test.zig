//! Hermetic MongrelKV conformance, security, RoPE, sparse-SWA, and hybrid-state
//! test suite exercising the canonical `mongrelkv.h` C11 library through Zig.

const std = @import("std");
const testing = std.testing;
const mk = @import("mongrelkv_c");
const mongrelkv = @import("root.zig");
const security = mongrelkv.security;
const page_mod = mongrelkv.page;

fn findConformanceDir(allocator: std.mem.Allocator) !?[]u8 {
    // Allow explicit override via env var without hardcoding any machine-specific path.
    if (std.c.getenv("MONGRELKV_CONFORMANCE_DIR")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) return try allocator.dupe(u8, s);
    }
    // Portable relative sibling layout (`../mongrelkv/conformance`).
    const candidates = [_][]const u8{
        "../mongrelkv/conformance",
        "../../mongrelkv/conformance",
    };
    for (candidates) |cand| {
        const vec = try std.fmt.allocPrint(allocator, "{s}/vectors.json", .{cand});
        defer allocator.free(vec);
        const vec_z = try allocator.dupeSentinel(u8, vec, 0);
        defer allocator.free(vec_z);
        if (std.c.access(vec_z.ptr, 0) == 0) {
            return try allocator.dupe(u8, cand);
        }
    }
    return null;
}

fn readLocalFile(allocator: std.mem.Allocator, base: []const u8, rel: []const u8) ![]u8 {
    const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ base, rel });
    defer allocator.free(full);
    const full_z = try allocator.dupeSentinel(u8, full, 0);
    defer allocator.free(full_z);
    const fd = std.c.open(full_z.ptr, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(allocator);
    var buf: [16384]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &buf, buf.len);
        if (n < 0) return error.ReadFailed;
        if (n == 0) break;
        try list.appendSlice(allocator, buf[0..@intCast(n)]);
    }
    return list.toOwnedSlice(allocator);
}

fn hashF32LeHex(vals: []const f32) [64]u8 {
    var ctx: mk.mk_sha256_ctx_t = undefined;
    mk.mk_sha256_init(&ctx);
    var le: [4]u8 = undefined;
    for (vals) |v| {
        std.mem.writeInt(u32, &le, @bitCast(v), .little);
        mk.mk_sha256_update(&ctx, &le, 4);
    }
    var dig: [32]u8 = undefined;
    mk.mk_sha256_final(&ctx, &dig);
    var hex: [65]u8 = undefined;
    mk.mk_hex_encode(&dig, 32, &hex);
    var out: [64]u8 = undefined;
    @memcpy(&out, hex[0..64]);
    return out;
}

fn sha256UpdateF32Le(ctx: *mk.mk_sha256_ctx_t, vals: []const f32) void {
    var le: [4]u8 = undefined;
    for (vals) |v| {
        std.mem.writeInt(u32, &le, @bitCast(v), .little);
        mk.mk_sha256_update(ctx, &le, 4);
    }
}

fn sha256FinalHex(ctx: *mk.mk_sha256_ctx_t) [64]u8 {
    var dig: [32]u8 = undefined;
    mk.mk_sha256_final(ctx, &dig);
    var hex: [65]u8 = undefined;
    mk.mk_hex_encode(&dig, 32, &hex);
    var out: [64]u8 = undefined;
    @memcpy(&out, hex[0..64]);
    return out;
}

fn boltE4bGeometry() mongrelkv.ModelGeometry {
    return .{
        .arch = .standard_or_gemma,
        .model_type = "gemma4",
        .num_hidden_layers = 42,
        .num_kv_shared_layers = 18,
        .hidden_size = 2560,
        .vocab_size = 262144,
        .max_context = 131072,
        .n_kv_heads = 2,
        .head_dim = 256,
        .global_head_dim = 512,
        .has_sliding_window = true,
        .sliding_window = 512,
        .sliding_window_pattern = 6,
        .rope_proportional = true,
        .rope_theta = 1_000_000.0,
        .rope_local_base = 10_000.0,
        .partial_rotary_factor_global = 0.25,
    };
}

test "mongrelkv conformance: all 15 positive fixtures match byte_len, CRC32, SHA-256, and dequantized FP32 digests" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const vec_bytes = try readLocalFile(a, dir, "vectors.json");
    defer a.free(vec_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, vec_bytes, .{});
    defer parsed.deinit();
    const pos_arr = parsed.value.object.get("positive").?.array.items;
    try testing.expectEqual(@as(usize, 15), pos_arr.len);

    for (pos_arr) |item| {
        const obj = item.object;
        const rel = obj.get("path").?.string;
        const fmt_s = obj.get("format").?.string;
        const exp_len: usize = @intCast(obj.get("byte_len").?.integer);
        const exp_crc: u32 = @intCast(obj.get("crc32").?.integer);
        const exp_sha = obj.get("sha256").?.string;

        const raw = try readLocalFile(a, dir, rel);
        defer a.free(raw);
        try testing.expectEqual(exp_len, raw.len);
        try testing.expectEqual(exp_crc, security.computeCrc32(raw));
        const actual_sha = security.computeSha256Hex(raw);
        try testing.expectEqualStrings(exp_sha, &actual_sha);

        if (std.mem.eql(u8, fmt_s, "MKKV")) {
            const strict_bolt: c_int = if (obj.get("strict_bolt_geometry")) |sb|
                (if (sb.bool) @as(c_int, 1) else @as(c_int, 0))
            else
                @as(c_int, 1);
            var p: mk.mk_mkkv_page_t = undefined;
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_parse(raw.ptr, raw.len, strict_bolt, &p));
            defer mk.mk_mkkv_page_free(&p);

            const is_mla = (p.scope == mk.MK_SCOPE_GENERIC_MLA);
            var hctx: mk.mk_sha256_ctx_t = undefined;
            mk.mk_sha256_init(&hctx);
            for (0..p.n_layers) |li| {
                const lv = p.layers[li];
                const elems: usize = @as(usize, p.n_tokens) * @as(usize, p.n_kv_heads) * @as(usize, lv.head_dim);
                const kf = try a.alloc(f32, elems);
                defer a.free(kf);
                if (is_mla) {
                    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_dequantize_layer(&p, li, kf.ptr, null, elems));
                    sha256UpdateF32Le(&hctx, kf);
                } else {
                    const vf = try a.alloc(f32, elems);
                    defer a.free(vf);
                    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_dequantize_layer(&p, li, kf.ptr, vf.ptr, elems));
                    sha256UpdateF32Le(&hctx, kf);
                    sha256UpdateF32Le(&hctx, vf);
                }
                if (li == 0) {
                    const first8 = obj.get("dequant_f32_first8").?.array.items;
                    for (first8, 0..) |ev, fi| {
                        const expected_f: f32 = switch (ev) {
                            .float => |f| @floatCast(f),
                            .integer => |iv| @floatFromInt(iv),
                            else => return error.InvalidJson,
                        };
                        try testing.expectEqual(expected_f, kf[fi]);
                    }
                }
            }
            const dq_sha = sha256FinalHex(&hctx);
            try testing.expectEqualStrings(obj.get("dequant_f32_le_sha256").?.string, &dq_sha);
        } else if (std.mem.eql(u8, fmt_s, "MHSP")) {
            var p: mk.mk_mhsp_page_t = undefined;
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mhsp_decode(raw.ptr, raw.len, &p));
            defer mk.mk_mhsp_page_free(&p);

            var kv_ctx: mk.mk_sha256_ctx_t = undefined;
            var st_ctx: mk.mk_sha256_ctx_t = undefined;
            mk.mk_sha256_init(&kv_ctx);
            mk.mk_sha256_init(&st_ctx);
            const kv_elems: usize = @as(usize, p.envelope.n_pos) * @as(usize, p.header.n_kv_heads) * @as(usize, p.header.head_dim);
            for (0..p.n_layer_rows) |i| {
                const l = p.layers[i];
                if ((l.row.presence & mk.MK_MHSP_PRESENCE_KV) != 0) {
                    const kf = try a.alloc(f32, kv_elems);
                    defer a.free(kf);
                    const vf = try a.alloc(f32, kv_elems);
                    defer a.free(vf);
                    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(l.k_bytes, l.kv_bytes_len, p.header.kv_type, p.envelope.n_pos, p.header.n_kv_heads, p.header.head_dim, kf.ptr, kv_elems));
                    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(l.v_bytes, l.kv_bytes_len, p.header.kv_type, p.envelope.n_pos, p.header.n_kv_heads, p.header.head_dim, vf.ptr, kv_elems));
                    sha256UpdateF32Le(&kv_ctx, kf);
                    sha256UpdateF32Le(&kv_ctx, vf);
                }
                if ((l.row.presence & mk.MK_MHSP_PRESENCE_GDN) != 0) {
                    sha256UpdateF32Le(&st_ctx, l.gdn_state[0..l.gdn_state_len]);
                }
            }
            const kv_sha = sha256FinalHex(&kv_ctx);
            const st_sha = sha256FinalHex(&st_ctx);
            const ple_sha = hashF32LeHex(p.ple_conv[0..p.ple_conv_len]);
            try testing.expectEqualStrings(obj.get("decoded_kv_f32_le_sha256").?.string, &kv_sha);
            try testing.expectEqualStrings(obj.get("decoded_state_f32_le_sha256").?.string, &st_sha);
            try testing.expectEqualStrings(obj.get("ple_conv_f32_le_sha256").?.string, &ple_sha);
        } else if (std.mem.eql(u8, fmt_s, "CHSP")) {
            var p: mk.mk_chsp_page_t = undefined;
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_chsp_decode(raw.ptr, raw.len, &p));
            defer mk.mk_chsp_page_free(&p);
            try testing.expectEqual(@as(u32, 0), p.header.rope_dim);

            var kv_ctx: mk.mk_sha256_ctx_t = undefined;
            var ssm_ctx: mk.mk_sha256_ctx_t = undefined;
            mk.mk_sha256_init(&kv_ctx);
            mk.mk_sha256_init(&ssm_ctx);
            for (0..p.n_mamba_layers) |i| {
                const ml = p.mamba_layers[i];
                sha256UpdateF32Le(&ssm_ctx, ml.ssm_state[0..ml.ssm_len]);
            }
            const kv_elems: usize = @as(usize, p.envelope.n_pos) * @as(usize, p.header.n_kv_heads) * @as(usize, p.header.head_dim);
            for (0..p.n_attn_layers) |i| {
                const al = p.attn_layers[i];
                const kf = try a.alloc(f32, kv_elems);
                defer a.free(kf);
                const vf = try a.alloc(f32, kv_elems);
                defer a.free(vf);
                try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(al.k_bytes, al.kv_bytes_len, p.header.kv_type, p.envelope.n_pos, p.header.n_kv_heads, p.header.head_dim, kf.ptr, kv_elems));
                try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(al.v_bytes, al.kv_bytes_len, p.header.kv_type, p.envelope.n_pos, p.header.n_kv_heads, p.header.head_dim, vf.ptr, kv_elems));
                sha256UpdateF32Le(&kv_ctx, kf);
                sha256UpdateF32Le(&kv_ctx, vf);
            }
            const kv_sha = sha256FinalHex(&kv_ctx);
            const ssm_sha = sha256FinalHex(&ssm_ctx);
            const lh_sha = hashF32LeHex(p.last_hidden[0..p.last_hidden_len]);
            try testing.expectEqualStrings(obj.get("decoded_kv_f32_le_sha256").?.string, &kv_sha);
            try testing.expectEqualStrings(obj.get("decoded_ssm_f32_le_sha256").?.string, &ssm_sha);
            try testing.expectEqualStrings(obj.get("last_hidden_f32_le_sha256").?.string, &lh_sha);
        }
    }
}

fn expectedCStatusForError(exp_err: []const u8) !c_int {
    if (std.mem.eql(u8, exp_err, "bad_magic")) return mk.MK_ERR_BAD_MAGIC;
    if (std.mem.eql(u8, exp_err, "bad_version")) return mk.MK_ERR_UNSUPPORTED_VERSION;
    if (std.mem.eql(u8, exp_err, "truncated")) return mk.MK_ERR_TRUNCATED;
    if (std.mem.eql(u8, exp_err, "trailing_bytes")) return mk.MK_ERR_TRAILING_BYTES;
    if (std.mem.eql(u8, exp_err, "nonzero_flags") or std.mem.eql(u8, exp_err, "enable_thinking_forbidden")) return mk.MK_ERR_BAD_FLAGS;
    if (std.mem.eql(u8, exp_err, "invalid_quant_id") or
        std.mem.eql(u8, exp_err, "unsupported_kv_type") or
        std.mem.eql(u8, exp_err, "non_canonical_int8") or
        std.mem.eql(u8, exp_err, "negative_scale") or
        std.mem.eql(u8, exp_err, "non_canonical_zero_scale")) return mk.MK_ERR_BAD_QUANT;
    if (std.mem.eql(u8, exp_err, "non_finite")) return mk.MK_ERR_NON_FINITE;
    if (std.mem.eql(u8, exp_err, "prefix_sha_mismatch")) return mk.MK_ERR_DIGEST_MISMATCH;
    if (std.mem.eql(u8, exp_err, "invalid_layer_id") or
        std.mem.eql(u8, exp_err, "n_pos_exceeds_tmax") or
        std.mem.eql(u8, exp_err, "invalid_header")) return mk.MK_ERR_BAD_HEADER;
    return error.InvalidJson;
}

test "mongrelkv conformance: all 38 adversarial negative fixtures fail closed" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const vec_bytes = try readLocalFile(a, dir, "vectors.json");
    defer a.free(vec_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, vec_bytes, .{});
    defer parsed.deinit();
    const neg_arr = parsed.value.object.get("negative").?.array.items;
    try testing.expectEqual(@as(usize, 38), neg_arr.len);

    for (neg_arr) |item| {
        const obj = item.object;
        const rel = obj.get("path").?.string;
        const fmt_s = obj.get("format").?.string;
        const exp_err = obj.get("expected_error").?.string;
        const want_st = try expectedCStatusForError(exp_err);
        const raw = try readLocalFile(a, dir, rel);
        defer a.free(raw);

        const strict_bolt_bool: bool = if (obj.get("strict_bolt_geometry")) |sb| sb.bool else true;
        if (std.mem.eql(u8, fmt_s, "MKKV")) {
            var p: mk.mk_mkkv_page_t = undefined;
            try testing.expectEqual(want_st, mk.mk_mkkv_parse(raw.ptr, raw.len, if (strict_bolt_bool) 1 else 0, &p));
        } else if (std.mem.eql(u8, fmt_s, "MHSP")) {
            var hp: mk.mk_mhsp_page_t = undefined;
            try testing.expectEqual(want_st, mk.mk_mhsp_decode(raw.ptr, raw.len, &hp));
        } else if (std.mem.eql(u8, fmt_s, "CHSP")) {
            var cp: mk.mk_chsp_page_t = undefined;
            try testing.expectEqual(want_st, mk.mk_chsp_decode(raw.ptr, raw.len, &cp));
        } else {
            try testing.expectEqual(@as(?page_mod.PageFormat, null), page_mod.detectFormat(raw));
            var p: mk.mk_mkkv_page_t = undefined;
            var hp: mk.mk_mhsp_page_t = undefined;
            var cp: mk.mk_chsp_page_t = undefined;
            try testing.expectEqual(want_st, mk.mk_mkkv_parse(raw.ptr, raw.len, 1, &p));
            try testing.expectEqual(want_st, mk.mk_mhsp_decode(raw.ptr, raw.len, &hp));
            try testing.expectEqual(want_st, mk.mk_chsp_decode(raw.ptr, raw.len, &cp));
        }

        const fmt = page_mod.detectFormat(raw);
        if (fmt == null) continue; // bad_magic fails closed on detectFormat

        var vp: security.VerifiedPage = .{
            .bytes = raw,
            .crc32 = security.computeCrc32(raw),
            .sha256_hex = security.computeSha256Hex(raw),
        };
        const geo: mongrelkv.ModelGeometry = switch (fmt.?) {
            .mkkv => boltE4bGeometry(),
            .mhsp => .{ .arch = .qwen4_hybrid },
            .chsp => .{ .arch = .nemotron_h_cascade },
        };
        try testing.expectError(
            error.DecodeFailed,
            page_mod.stageVerifiedPage(a, &vp, &geo, .{ .strict_bolt_geometry = strict_bolt_bool }) catch |err| switch (err) {
                error.NonFiniteValue, error.DecodeFailed, error.UnknownMagic, error.GeometryMismatch, error.UnsupportedArchitecture => error.DecodeFailed,
                else => err,
            },
        );
    }

    // Numeric parity vector (68th vector in v1.2.0 suite: direct FP32 division boundary).
    const q8_obj = parsed.value.object.get("numeric_parity").?.object.get("q8_0_direct_division_boundary").?.object;
    const inp_arr = q8_obj.get("input_f32_32").?.array.items;
    var inp_f32: [32]f32 = undefined;
    for (inp_arr, 0..) |iv, idx| {
        inp_f32[idx] = switch (iv) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => return error.InvalidJson,
        };
    }
    var q8_ptr: ?[*]u8 = null;
    var q8_len: usize = 0;
    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_quantize_q8_0(&inp_f32, inp_f32.len, &q8_ptr, &q8_len));
    defer mk.mk_free(q8_ptr);
    try testing.expectEqual(@as(usize, 34), q8_len);
    var q8_hex: [69]u8 = undefined;
    mk.mk_hex_encode(q8_ptr.?, 34, &q8_hex);
    try testing.expectEqualStrings(q8_obj.get("expected_q8_0_hex").?.string, q8_hex[0..68]);
}

test "mongrelkv conformance: all 3 RoPE rebasing fixtures match within 1e-6 with bit-exact unrotated dims" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const vec_bytes = try readLocalFile(a, dir, "vectors.json");
    defer a.free(vec_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, vec_bytes, .{});
    defer parsed.deinit();
    const rope_arr = parsed.value.object.get("rope").?.array.items;
    try testing.expectEqual(@as(usize, 3), rope_arr.len);

    for (rope_arr) |item| {
        const obj = item.object;
        const in_bytes = try readLocalFile(a, dir, obj.get("input_f32_path").?.string);
        defer a.free(in_bytes);
        const exp_bytes = try readLocalFile(a, dir, obj.get("expected_f32_path").?.string);
        defer a.free(exp_bytes);
        try testing.expectEqual(in_bytes.len, exp_bytes.len);

        const n_f32 = in_bytes.len / 4;
        const work = try a.alloc(f32, n_f32);
        defer a.free(work);
        const orig = try a.alloc(f32, n_f32);
        defer a.free(orig);
        const exp = try a.alloc(f32, n_f32);
        defer a.free(exp);
        for (0..n_f32) |i| {
            work[i] = @bitCast(std.mem.readInt(u32, in_bytes[i * 4 ..][0..4], .little));
            orig[i] = work[i];
            exp[i] = @bitCast(std.mem.readInt(u32, exp_bytes[i * 4 ..][0..4], .little));
        }

        const style_str = obj.get("style").?.string;
        const style: page_mod.RopeStyle = if (std.mem.eql(u8, style_str, "gemma4_proportional"))
            .proportional
        else if (std.mem.eql(u8, style_str, "neox"))
            .neox
        else
            .norm;
        const head_dim: usize = @intCast(obj.get("head_dim").?.integer);
        const rope_dim: usize = @intCast(obj.get("rope_dim").?.integer);
        const n_vecs: usize = @intCast(obj.get("n_vectors").?.integer);
        const delta_pos: i64 = @intCast(obj.get("delta_pos").?.integer);
        const rope_base: f64 = obj.get("rope_base").?.float;
        const freq_scale: f64 = obj.get("freq_scale").?.float;
        const tol: f64 = obj.get("max_abs_tol").?.float;

        try page_mod.rebaseRopeKeysF32(work, n_vecs, delta_pos, style, head_dim, rope_dim, rope_base, freq_scale, false, 0.0);

        for (0..n_f32) |i| {
            const diff = @abs(@as(f64, work[i]) - @as(f64, exp[i]));
            try testing.expect(diff <= tol);
        }
        // Unrotated coordinates MUST be preserved bit-for-bit.
        const ranges = obj.get("unrotated_exact_ranges").?.array.items;
        for (0..n_vecs) |v| {
            for (ranges) |rng| {
                const lo: usize = @intCast(rng.array.items[0].integer);
                const hi: usize = @intCast(rng.array.items[1].integer);
                for (lo..hi) |d| {
                    const idx = v * head_dim + d;
                    try testing.expectEqual(@as(u32, @bitCast(orig[idx])), @as(u32, @bitCast(work[idx])));
                }
            }
        }
    }

    // Fail-closed checks: post-RoPE K-norm and YaRN ext_factor != 0 must fail closed on non-zero delta_pos.
    var dummy = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    try testing.expectError(error.UnsupportedRopeRebase, page_mod.rebaseRopeKeysF32(&dummy, 1, 8, .neox, 4, 4, 10000.0, 1.0, true, 0.0));
    try testing.expectError(error.UnsupportedRopeRebase, page_mod.rebaseRopeKeysF32(&dummy, 1, 8, .neox, 4, 4, 10000.0, 1.0, false, 1.0));
}

test "mongrelkv conformance: golden HMAC, bound provenance bundle, cache_salt_golden, and all 8 negative security cases" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const vec_bytes = try readLocalFile(a, dir, "vectors.json");
    defer a.free(vec_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, vec_bytes, .{});
    defer parsed.deinit();

    // 1. Golden HMAC-SHA256 manifest.
    const golden_json = try readLocalFile(a, dir, "security/golden_manifest.json");
    defer a.free(golden_json);
    try security.verifyManifestHmac(golden_json, "mindfall-hmac-golden-key");
    try testing.expectError(error.ManifestHmacMismatch, security.verifyManifestHmac(golden_json, "wrong-hmac-key"));
    try testing.expectError(error.InvalidHmacKey, security.verifyManifestHmac(golden_json, ""));

    // 2. Complete bound provenance bundle via confined loader.
    const sec_dir = try std.fmt.allocPrint(a, "{s}/security", .{dir});
    defer a.free(sec_dir);
    const dirs = [_][]const u8{sec_dir};
    const bb = parsed.value.object.get("security").?.object.get("bound_bundle").?.object;

    var loaded = try security.loadConfinedPage(a, "bound_page.mkkv", .{
        .allowed_dirs = &dirs,
        .hmac_key = bb.get("hmac_key_utf8").?.string,
        .expected_crc32 = @intCast(bb.get("expected_crc32").?.integer),
        .expected_sha256_hex = bb.get("expected_page_sha256").?.string,
        .expected_system_prompt_sha256 = bb.get("expected_system_prompt_sha256").?.string,
        .expected_base_fingerprint = bb.get("expected_vo_basis_sha256").?.string,
        .expected_is_oscar_rv_folded = bb.get("expected_is_oscar_rv_folded").?.bool,
    });
    defer loaded.deinit(a);
    try testing.expect(loaded.has_manifest);
    try testing.expectEqual(@as(?bool, true), loaded.is_oscar_rv_folded);

    // Local `mindfall_base_fingerprint.json` parsing.
    const local_fp = (try security.readBaseFingerprintFromDir(a, sec_dir)).?;
    try testing.expectEqualStrings(bb.get("expected_vo_basis_sha256").?.string, &local_fp.vo_basis_sha256.?);
    try testing.expectEqual(@as(?bool, true), local_fp.is_oscar_rv_folded);

    // 3. Negative security: corrupt CRC32.
    const neg_dir = try std.fmt.allocPrint(a, "{s}/negative", .{dir});
    defer a.free(neg_dir);
    const neg_dirs = [_][]const u8{neg_dir};
    try testing.expectError(error.Crc32Mismatch, security.loadConfinedPage(a, "mkkv_corrupt_crc32.mkkv", .{
        .allowed_dirs = &neg_dirs,
        .expected_crc32 = 1280629799,
    }));

    // 4. Negative security: system_prompt_sha256 mismatch.
    try testing.expectError(error.SystemPromptSha256Mismatch, security.loadConfinedPage(a, "bound_page.mkkv", .{
        .allowed_dirs = &dirs,
        .expected_system_prompt_sha256 = "0000000000000000000000000000000000000000000000000000000000000000",
    }));

    // 5. Negative security: base_fingerprint mismatch.
    try testing.expectError(error.BaseFingerprintMismatch, security.loadConfinedPage(a, "bound_page.mkkv", .{
        .allowed_dirs = &dirs,
        .expected_base_fingerprint = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
    }));

    // 6. Negative security: manifest-less provenance bypass MUST fail closed (system prompt, base_fp, and all 4 hybrid fps).
    const raw_copy = try a.dupe(u8, loaded.bytes);
    defer a.free(raw_copy);
    try testing.expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_system_prompt_sha256 = bb.get("expected_system_prompt_sha256").?.string,
    }));
    try testing.expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_base_fingerprint = bb.get("expected_vo_basis_sha256").?.string,
    }));
    try testing.expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_model_fingerprint = "model-fp-expected",
    }));
    try testing.expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_tokenizer_fingerprint = "tok-fp-expected",
    }));
    try testing.expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_adapter_fingerprint = "adapter-fp-expected",
    }));
    try testing.expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_prefix_token_sha256 = bb.get("expected_page_sha256").?.string,
    }));

    // 7. Strict closed-schema & boolean checks (unknown/duplicate keys, string "false", enable_thinking: true).
    const canonical_base =
        "\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[0,0]," ++
        "\"policy_generation\":0,\"transaction_generation\":0,\"valid_from_ts\":0,\"valid_to_ts\":0," ++
        "\"content_hash\":\"\",\"source_byte_ranges\":[],\"tokenizer_fingerprint\":\"\",\"token_ids\":[]," ++
        "\"byte_token_map\":[],\"embedder_fingerprint\":\"\",\"representation_kind\":\"\",\"model_fingerprint\":\"\"," ++
        "\"adapter_fingerprint\":null,\"layer_set\":[],\"shape\":[],\"dtype\":\"\",\"quantization\":\"\"," ++
        "\"position_contract\":\"\",\"payload_reference\":\"\",\"checksum\":\"\"";
    try testing.expectError(
        error.InvalidManifestJson,
        security.parseManifestJson(a, "{" ++ canonical_base ++ ",\"base_fingerprint\":{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"is_oscar_rv_folded\":\"false\"}}"),
    );
    try testing.expectError(
        error.InvalidManifestJson,
        security.parseManifestJson(a, "{" ++ canonical_base ++ ",\"enable_thinking\":\"false\"}"),
    );
    try testing.expectError(
        error.EnableThinkingForbidden,
        security.parseManifestJson(a, "{" ++ canonical_base ++ ",\"enable_thinking\":true}"),
    );

    // 8. Official Pass 2 negative security fixtures: pretty golden HMAC, unknown field, duplicate key, and unbound HMAC.
    const pretty_json = try readLocalFile(a, dir, "security/golden_manifest_pretty.json");
    defer a.free(pretty_json);
    try security.verifyManifestHmac(pretty_json, "mindfall-hmac-golden-key");

    const unknown_json = try readLocalFile(a, dir, "security/unknown_field_manifest.json");
    defer a.free(unknown_json);
    try testing.expectError(error.InvalidManifestJson, security.parseManifestJson(a, unknown_json));
    try testing.expectError(error.InvalidManifestJson, security.verifyPageAndManifest(a, raw_copy, unknown_json, null, .{}));

    const dup_json = try readLocalFile(a, dir, "security/duplicate_key_manifest.json");
    defer a.free(dup_json);
    try testing.expectError(error.InvalidManifestJson, security.parseManifestJson(a, dup_json));
    try testing.expectError(error.InvalidManifestJson, security.verifyPageAndManifest(a, raw_copy, dup_json, null, .{}));

    const unbound_json = try readLocalFile(a, dir, "security/unbound_hmac_manifest.json");
    defer a.free(unbound_json);
    const bound_raw = try readLocalFile(a, dir, "security/bound_page.raw");
    defer a.free(bound_raw);
    try testing.expectError(error.CombinedChecksumMismatch, security.verifyPageAndManifest(a, raw_copy, unbound_json, bound_raw, .{
        .hmac_key = "mongrelkv-conformance-bundle-key",
    }));

    // 9. Normative `spec/SECURITY.md` §5 `cache_salt_golden` exact match.
    const csg = parsed.value.object.get("security").?.object.get("cache_salt_golden").?.object;
    const csg_pages_json = csg.get("page_sha256s").?.array.items;
    const csg_pages = try a.alloc([]const u8, csg_pages_json.len);
    defer a.free(csg_pages);
    for (csg_pages_json, 0..) |pv, idx| csg_pages[idx] = pv.string;
    const computed_salt = security.computePrefixCacheIsolationSalt(
        csg.get("tenant_id").?.string,
        csg_pages,
        csg.get("system_prompt_sha256").?.string,
        csg.get("base_fingerprint").?.string,
        @intCast(csg.get("pos_offset").?.integer),
    );
    try testing.expectEqualStrings(csg.get("expected_salt").?.string, &computed_salt);

    // 10. Hybrid MHSP envelope<->manifest cross-check (family, representation_kind, n_pos, tmax, captured_token_origin).
    const mhsp_bytes = try readLocalFile(a, dir, "positive/mhsp_v2_int8_g32.mhsp");
    defer a.free(mhsp_bytes);
    const bad_mhsp_manifests = [_][]const u8{
        "{" ++ canonical_base ++ ",\"family\":\"cascade\"}",
        "{" ++ canonical_base ++ ",\"n_pos\":999}",
        "{" ++ canonical_base ++ ",\"tmax\":999999}",
        "{" ++ canonical_base ++ ",\"captured_token_origin\":4}",
        "{" ++ canonical_base ++ ",\"prefix_token_sha256\":\"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff\"}",
    };
    for (bad_mhsp_manifests, 0..) |bm, idx| {
        const exp_err = if (idx == 3) error.InvalidManifestJson else error.HybridFingerprintMismatch;
        try testing.expectError(exp_err, security.verifyPageAndManifest(a, mhsp_bytes, bm, null, .{}));
    }
}

test "mongrelkv security: confined POSIX loader rejects empty allowlist, traversal, NUL, symlinks, and FIFOs" {
    const a = testing.allocator;

    // Empty allowlist disables disk loading.
    try testing.expectError(error.DiskLoadingDisabled, security.readFileConfined(a, &.{}, "foo.mkkv", 1024));

    // Create temp directory tree with regular file, symlink, dir symlink, and POSIX FIFO.
    var pid_buf: [64]u8 = undefined;
    const base_dir = try std.fmt.bufPrint(&pid_buf, "/tmp/mlx_serve_mk_sec_{d}", .{std.c.getpid()});
    const base_z = try a.dupeSentinel(u8, base_dir, 0);
    defer a.free(base_z);
    _ = std.c.mkdir(base_z.ptr, 0o700);
    defer {
        // Best-effort cleanup of test fixtures.
        const files = [_][]const u8{ "ok.mkkv", "leaf_link.mkkv", "sub_link", "sub/nested.mkkv", "pipe.fifo", "big.mkkv" };
        for (files) |f| {
            if (std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ base_dir, f }, 0)) |p| {
                _ = std.c.unlink(p.ptr);
                a.free(p);
            } else |_| {}
        }
        if (std.fmt.allocPrintSentinel(a, "{s}/sub", .{base_dir}, 0)) |p| {
            _ = std.c.rmdir(p.ptr);
            a.free(p);
        } else |_| {}
        _ = std.c.rmdir(base_z.ptr);
    }

    const ok_path = try std.fmt.allocPrintSentinel(a, "{s}/ok.mkkv", .{base_dir}, 0);
    defer a.free(ok_path);
    {
        const fd = std.c.open(ok_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        const payload = "MKKV-TEST-BYTES";
        try testing.expectEqual(@as(isize, payload.len), std.c.write(fd, payload.ptr, payload.len));
    }

    const sub_dir = try std.fmt.allocPrintSentinel(a, "{s}/sub", .{base_dir}, 0);
    defer a.free(sub_dir);
    _ = std.c.mkdir(sub_dir.ptr, 0o700);

    const nested_path = try std.fmt.allocPrintSentinel(a, "{s}/sub/nested.mkkv", .{base_dir}, 0);
    defer a.free(nested_path);
    {
        const fd = std.c.open(nested_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        const payload = "NESTED";
        try testing.expectEqual(@as(isize, payload.len), std.c.write(fd, payload.ptr, payload.len));
    }

    const leaf_link = try std.fmt.allocPrintSentinel(a, "{s}/leaf_link.mkkv", .{base_dir}, 0);
    defer a.free(leaf_link);
    _ = std.c.unlink(leaf_link.ptr);
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(ok_path.ptr, leaf_link.ptr));

    const sub_link = try std.fmt.allocPrintSentinel(a, "{s}/sub_link", .{base_dir}, 0);
    defer a.free(sub_link);
    _ = std.c.unlink(sub_link.ptr);
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(sub_dir.ptr, sub_link.ptr));

    const fifo_path = try std.fmt.allocPrintSentinel(a, "{s}/pipe.fifo", .{base_dir}, 0);
    defer a.free(fifo_path);
    _ = std.c.unlink(fifo_path.ptr);
    const mkfifo = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    }.mkfifo;
    try testing.expectEqual(@as(c_int, 0), mkfifo(fifo_path.ptr, 0o600));

    const dirs = [_][]const u8{base_dir};
    // Valid regular file succeeds.
    const r = try security.readFileConfined(a, &dirs, "ok.mkkv", 1024);
    defer a.free(r.bytes);
    try testing.expectEqualStrings("MKKV-TEST-BYTES", r.bytes);

    // Path syntax rejections: empty, NUL, `..`, `~`.
    try testing.expectError(error.InvalidPath, security.readFileConfined(a, &dirs, "", 1024));
    try testing.expectError(error.InvalidPath, security.readFileConfined(a, &dirs, "ok\x00.mkkv", 1024));
    try testing.expectError(error.InvalidPath, security.readFileConfined(a, &dirs, "~/ok.mkkv", 1024));
    try testing.expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "../etc/passwd", 1024));
    try testing.expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "/etc/passwd", 1024));

    // Symlink rejections: leaf symlink AND intermediate directory symlink.
    try testing.expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "leaf_link.mkkv", 1024));
    try testing.expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "sub_link/nested.mkkv", 1024));

    // Non-blocking POSIX FIFO rejection (must not hang!).
    try testing.expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "pipe.fifo", 1024));

    // Size ceiling enforcement.
    try testing.expectError(error.SizeLimitExceeded, security.readFileConfined(a, &dirs, "ok.mkkv", 4));
}

test "mongrelkv security: prefix-cache isolation salt and standard spoofing escape" {
    const a = testing.allocator;
    const pages_a = [_][]const u8{"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"};
    const pages_b = [_][]const u8{"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"};

    const s1 = security.computePrefixCacheIsolationSalt("tenant-a", &pages_a, "sys1", "fp1", 0);
    const s2 = security.computePrefixCacheIsolationSalt("tenant-b", &pages_a, "sys1", "fp1", 0);
    const s3 = security.computePrefixCacheIsolationSalt("tenant-a", &pages_a, "sys1", "fp1", 64);
    const s4 = security.computePrefixCacheIsolationSalt("tenant-a", &pages_b, "sys1", "fp1", 0);
    try testing.expect(std.mem.startsWith(u8, &s1, "mongrelkv:"));
    try testing.expect(!std.mem.eql(u8, &s1, &s2));
    try testing.expect(!std.mem.eql(u8, &s1, &s3));
    try testing.expect(!std.mem.eql(u8, &s1, &s4));
    try testing.expect(security.variantFromIsolationSalt(&s1) != 0);
    try testing.expect(security.variantFromIsolationSalt(&s1) != security.variantFromIsolationSalt(&s2));

    // Spoofing escape: standard request supplying "mongrelkv:..." is prefixed with "standard:".
    const escaped = try security.escapeStandardCacheSalt(a, "mongrelkv:deadbeef");
    defer a.free(escaped);
    try testing.expectEqualStrings("standard:mongrelkv:deadbeef", escaped);

    const normal = try security.escapeStandardCacheSalt(a, "my-tenant-salt");
    defer a.free(normal);
    try testing.expectEqualStrings("my-tenant-salt", normal);

    // Hash-space separation on standard cache keys.
    try testing.expect(security.hashEscapedStandardCacheSalt(1, "mongrelkv:abc") != std.hash.Wyhash.hash(1, "mongrelkv:abc"));
    try testing.expectEqual(security.hashEscapedStandardCacheSalt(1, "plain"), std.hash.Wyhash.hash(1, "plain"));
}

test "mongrelkv hydration: sparse global-only MKKV v2 leaves SWA layers empty, supports RoPE rebasing, and blocks TOCTOU" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const raw = try readLocalFile(a, dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    defer a.free(raw);
    const sha = security.computeSha256Hex(raw);
    const crc = security.computeCrc32(raw);

    var vp: security.VerifiedPage = .{
        .bytes = raw,
        .crc32 = crc,
        .sha256_hex = sha,
        .captured_token_origin = 0,
    };
    const geo = boltE4bGeometry();

    // Stage with pos_offset = 64 (triggers FP64 proportional RoPE rebasing on global layers {5, 11, 17, 23}).
    var staged = try page_mod.stageVerifiedPage(a, &vp, &geo, .{
        .pos_offset = 64,
        .tenant_id = "tenant-1",
        .strict_bolt_geometry = true,
    });
    defer staged.deinit();

    try testing.expectEqual(page_mod.PageFormat.mkkv, staged.format);
    try testing.expectEqual(@as(u16, 2), staged.version);
    try testing.expectEqual(@as(u32, 4), staged.n_tokens);
    try testing.expectEqual(@as(u32, 64), staged.pos_offset);
    try testing.expect(staged.sparse_swa_compacted);
    try testing.expectEqual(@as(usize, 4), staged.kv_layers.len);

    // Stage at pos_offset = 0 and hydrate atomically into CpuReferenceCache.
    var staged0 = try page_mod.stageVerifiedPage(a, &vp, &geo, .{
        .pos_offset = 0,
        .tenant_id = "tenant-1",
        .strict_bolt_geometry = true,
    });
    defer staged0.deinit();

    var cache = try mongrelkv.CpuReferenceCache.init(a, 42);
    defer cache.deinit();

    // TOCTOU tamper MUST fail closed with ZERO mutation of live cache.
    try testing.expectError(error.ToctouMismatch, cache.hydrateAtomic(&staged0, &sha, crc ^ 1));
    try testing.expectEqual(@as(u32, 0), cache.step);
    try testing.expect(!cache.layers[5].initialized);

    // Valid atomic hydration populates ONLY global layers {5, 11, 17, 23}; SWA layers stay strictly empty (0 phantom keys).
    try cache.hydrateAtomic(&staged0, &sha, crc);
    try testing.expectEqual(@as(u32, 4), cache.step);
    const globals = [_]usize{ 5, 11, 17, 23 };
    for (0..42) |li| {
        const is_g = for (globals) |g| {
            if (g == li) break true;
        } else false;
        if (is_g) {
            try testing.expect(cache.layers[li].initialized);
            try testing.expectEqual(@as(u32, 4), cache.layers[li].offset);
        } else {
            try testing.expect(!cache.layers[li].initialized);
            try testing.expectEqual(@as(u32, 0), cache.layers[li].offset);
            try testing.expectEqual(@as(usize, 0), cache.layers[li].k_bhtd.items.len);
        }
    }

    // MKKV scope containing local SWA layer 22 MUST fail closed on non-zero delta_pos (`spec/MKKV-v2.md` §6),
    // whether pos_offset > 0 or captured_token_origin > 0 with pos_offset == 0.
    const raw_local = try readLocalFile(a, dir, "positive/mkkv_v1_fa_plus_22_int4.mkkv");
    defer a.free(raw_local);
    var vp_local: security.VerifiedPage = .{
        .bytes = raw_local,
        .crc32 = security.computeCrc32(raw_local),
        .sha256_hex = security.computeSha256Hex(raw_local),
    };
    try testing.expectError(error.UnsupportedRopeRebase, page_mod.stageVerifiedPage(a, &vp_local, &geo, .{ .pos_offset = 16 }));
    vp_local.captured_token_origin = 64;
    try testing.expectError(error.UnsupportedRopeRebase, page_mod.stageVerifiedPage(a, &vp_local, &geo, .{ .pos_offset = 0 }));

    // MKKV `captured_token_origin` (P_orig = 64):
    // - pos_offset = 64 => delta_pos = 0 => bit-exact unrotated keys (no double rotation!)
    // - pos_offset = 0  => delta_pos = -64 => keys rotated back by -64.
    var vp_orig64 = vp;
    vp_orig64.captured_token_origin = 64;
    var staged_same_orig = try page_mod.stageVerifiedPage(a, &vp_orig64, &geo, .{
        .pos_offset = 64,
        .tenant_id = "tenant-1",
        .strict_bolt_geometry = true,
    });
    defer staged_same_orig.deinit();
    try testing.expectEqualSlices(u16, staged0.kv_layers[0].k_bhtd_bf16, staged_same_orig.kv_layers[0].k_bhtd_bf16);

    var staged_neg_delta = try page_mod.stageVerifiedPage(a, &vp_orig64, &geo, .{
        .pos_offset = 0,
        .tenant_id = "tenant-1",
        .strict_bolt_geometry = true,
    });
    defer staged_neg_delta.deinit();
    try testing.expect(!std.mem.eql(u16, staged0.kv_layers[0].k_bhtd_bf16, staged_neg_delta.kv_layers[0].k_bhtd_bf16));
}

test "mongrelkv hydration: circular QSA ring linearization and exact PLE ngram tail extraction" {
    const a = testing.allocator;

    // Build a 64-slot circular ring with idx_hd = 2 where slot `s` holds `[s, s + 0.5]`.
    var ring: [64 * 2]f32 = undefined;
    for (0..64) |s| {
        ring[s * 2] = @floatFromInt(s);
        ring[s * 2 + 1] = @as(f32, @floatFromInt(s)) + 0.5;
    }

    // n_pos = 10 -> trailing 10 chronological rows are slots 0..9 (unpooled rem=2 at end are 8, 9).
    const lin10 = try page_mod.linearizeCircularQsaRing(a, &ring, 2, 10, 32);
    defer a.free(lin10.data);
    try testing.expectEqual(@as(u32, 10), lin10.rows);
    try testing.expectEqual(@as(f32, 8.0), lin10.data[8 * 2]);
    try testing.expectEqual(@as(f32, 9.0), lin10.data[9 * 2]);

    // n_pos = 65 -> wraps past 64! Trailing 32 rows are logical positions 33..64 -> circular slots 33..63, then 0!
    const lin65 = try page_mod.linearizeCircularQsaRing(a, &ring, 2, 65, 32);
    defer a.free(lin65.data);
    try testing.expectEqual(@as(u32, 32), lin65.rows);
    try testing.expectEqual(@as(f32, 33.0), lin65.data[0]);
    try testing.expectEqual(@as(f32, 63.0), lin65.data[30 * 2]);
    try testing.expectEqual(@as(f32, 0.0), lin65.data[31 * 2]);
    try testing.expectEqual(@as(f32, 0.5), lin65.data[31 * 2 + 1]);

    // PLE ngram_size = 3 => ctx_len = 2; eos = 248044.
    // Short history [42] -> left-padded [248044, 42, ...].
    const short_hist = [_]i32{42};
    const p_short = page_mod.extractPlePrevTail(&short_hist, 3, 248044);
    try testing.expectEqualSlices(u32, &.{ 248044, 42 }, p_short[0..2]);

    // Long history (100 tokens: 0..99) -> exact last 2 tokens [98, 99], NEVER [92, 93]!
    var long_hist: [100]i32 = undefined;
    for (0..100) |idx| long_hist[idx] = @intCast(idx);
    const p_long = page_mod.extractPlePrevTail(&long_hist, 3, 248044);
    try testing.expectEqualSlices(u32, &.{ 98, 99 }, p_long[0..2]);
}

test "mongrelkv hydration: MHSP v2 (Qwen4) and CHSP v2 (Cascade 3) hydrate on matching arch and fail closed otherwise" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const gemma_geo = boltE4bGeometry();

    // 1. MHSP v2 Int8Group32: fails closed on Gemma4, succeeds on Qwen4 hybrid.
    const mhsp_raw = try readLocalFile(a, dir, "positive/mhsp_v2_int8_g32.mhsp");
    defer a.free(mhsp_raw);
    const mhsp_sha = security.computeSha256Hex(mhsp_raw);
    const mhsp_crc = security.computeCrc32(mhsp_raw);
    var mhsp_vp: security.VerifiedPage = .{ .bytes = mhsp_raw, .crc32 = mhsp_crc, .sha256_hex = mhsp_sha };

    try testing.expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &mhsp_vp, &gemma_geo, .{}));

    const qwen_geo: mongrelkv.ModelGeometry = .{ .arch = .qwen4_hybrid, .model_type = "qwen4_exp" };
    try testing.expectError(error.UnsupportedPosOffset, page_mod.stageVerifiedPage(a, &mhsp_vp, &qwen_geo, .{ .pos_offset = 4 }));

    var mhsp_staged = try page_mod.stageVerifiedPage(a, &mhsp_vp, &qwen_geo, .{});
    defer mhsp_staged.deinit();
    try testing.expectEqual(page_mod.PageFormat.mhsp, mhsp_staged.format);
    try testing.expectEqual(@as(u16, 2), mhsp_staged.version);
    try testing.expectEqual(@as(u32, 4), mhsp_staged.n_tokens);
    try testing.expectEqual(@as(usize, 1), mhsp_staged.kv_layers.len);
    try testing.expectEqual(@as(usize, 1), mhsp_staged.recurrent_layers.len);
    try testing.expect(mhsp_staged.ple_conv_f32.len > 0);

    var qcache = try mongrelkv.CpuReferenceCache.init(a, 4);
    defer qcache.deinit();
    try qcache.hydrateAtomic(&mhsp_staged, &mhsp_sha, mhsp_crc);
    try testing.expectEqual(@as(u32, 4), qcache.step);

    // 2. CHSP v2 Int8Group32: fails closed on Gemma4 & Qwen4, succeeds on Nemotron-H / Cascade 3 with pure-NoPE preserved.
    const chsp_raw = try readLocalFile(a, dir, "positive/chsp_v2_int8_g32.chsp");
    defer a.free(chsp_raw);
    const chsp_sha = security.computeSha256Hex(chsp_raw);
    const chsp_crc = security.computeCrc32(chsp_raw);
    var chsp_vp: security.VerifiedPage = .{ .bytes = chsp_raw, .crc32 = chsp_crc, .sha256_hex = chsp_sha };

    try testing.expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &chsp_vp, &gemma_geo, .{}));
    try testing.expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &chsp_vp, &qwen_geo, .{}));

    const cascade_geo: mongrelkv.ModelGeometry = .{ .arch = .nemotron_h_cascade, .model_type = "nemotron_h" };
    try testing.expectError(error.UnsupportedPosOffset, page_mod.stageVerifiedPage(a, &chsp_vp, &cascade_geo, .{ .pos_offset = 1 }));

    var chsp_staged = try page_mod.stageVerifiedPage(a, &chsp_vp, &cascade_geo, .{});
    defer chsp_staged.deinit();
    try testing.expectEqual(page_mod.PageFormat.chsp, chsp_staged.format);
    try testing.expectEqual(@as(u16, 2), chsp_staged.version);
    try testing.expectEqual(@as(u32, 0), chsp_staged.chsp_rope_dim);
    try testing.expectEqual(@as(usize, 2), chsp_staged.recurrent_layers.len);
    try testing.expectEqual(@as(usize, 1), chsp_staged.kv_layers.len);
    try testing.expect(chsp_staged.last_hidden_f32.len > 0);

    var ccache = try mongrelkv.CpuReferenceCache.init(a, 8);
    defer ccache.deinit();
    try ccache.hydrateAtomic(&chsp_staged, &chsp_sha, chsp_crc);
    try testing.expectEqual(@as(u32, 4), ccache.step);
}

test "mongrelkv server API validation: fail-closed HTTP 400 on disabled dir, invalid pages, provenance mismatch, and zero overhead when disabled" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const geo = boltE4bGeometry();
    const req_mod = mongrelkv.request;

    // 1. Standard request without MongrelKV fields: zero-overhead bypass (`hasAnyField == false`).
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"model\":\"gemma4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
        defer p.deinit();
        try testing.expect(!req_mod.hasAnyField(p.value.object));
        var prep: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(req_mod.prepareForRequest(a, p.value.object, null, &geo, null, false, false, &prep) == null);
        try testing.expect(prep == null);
    }

    // 1b. `hasAnyField` detects every MongrelKV parameter.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_pos_offset\":0}", .{});
        defer p.deinit();
        try testing.expect(req_mod.hasAnyField(p.value.object));
    }

    // 2. Request with mongrel_kv_page when --enable-mongrel-kv-dir is NOT configured -> HTTP 400.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"bound_page.mkkv\"}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, null, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
        try testing.expect(prep == null);
    }

    // 3. Configure allowlisted directory pointing at conformance/security.
    const sec_dir = try std.fmt.allocPrint(a, "{s}/security", .{dir});
    defer a.free(sec_dir);
    const neg_dir = try std.fmt.allocPrint(a, "{s}/negative", .{dir});
    defer a.free(neg_dir);
    const pos_dir = try std.fmt.allocPrint(a, "{s}/positive", .{dir});
    defer a.free(pos_dir);
    const allowed = [_][]const u8{ sec_dir, pos_dir, neg_dir };
    const key_copy = try a.dupe(u8, "mongrelkv-conformance-bundle-key");
    defer a.free(key_copy);
    const lcfg: mongrelkv.LaunchConfig = .{
        .arena = .init(a),
        .allowed_dirs = &allowed,
        .hmac_key = key_copy,
        .allow_inline_pages = false,
    };

    // 4. Inline base64 disabled by default -> HTTP 400.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page_b64\":\"TUtLVg==\"}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &lcfg, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
    }

    // 5. Embedded engine rejected -> HTTP 400.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"bound_page.mkkv\"}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &lcfg, &geo, null, true, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
    }

    // 6. Path traversal rejected -> HTTP 400.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"../negative/bad_magic.bin\"}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &lcfg, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
    }

    // 7. Vision input + non-zero pos_offset rejected -> HTTP 400.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"mongrel_kv_pos_offset\":16}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &lcfg, &geo, null, false, true, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
    }

    // 8. Corrupt/negative binary page in allowlisted dir -> HTTP 400.
    {
        const no_hmac_cfg: mongrelkv.LaunchConfig = .{ .arena = .init(a), .allowed_dirs = &allowed };
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"mkkv_nan_bf16.mkkv\"}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &no_hmac_cfg, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
    }

    // 9. MHSP page against Gemma4 model -> HTTP 400 UnsupportedArchitecture.
    {
        const no_hmac_cfg: mongrelkv.LaunchConfig = .{ .arena = .init(a), .allowed_dirs = &allowed };
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"mhsp_v2_int8_g32.mhsp\"}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &no_hmac_cfg, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
    }

    // 10. Bound bundle with mismatching chat system prompt -> HTTP 400.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"bound_page.mkkv\",\"messages\":[{\"role\":\"system\",\"content\":\"wrong system prompt\"},{\"role\":\"user\",\"content\":\"q\"}]}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &lcfg, &geo, sec_dir, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
    }

    // 10b. Request attempting to enable thinking mode while hydrating MongrelKV -> HTTP 400.
    {
        const no_hmac_cfg: mongrelkv.LaunchConfig = .{ .arena = .init(a), .allowed_dirs = &allowed };
        const bad_reqs = [_][]const u8{
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"enable_thinking\":true}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"enable_thinking\":\"false\"}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"enable_thinking\":true}}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":{\"type\":\"enabled\"}}",
        };
        for (bad_reqs) |body| {
            const p = try std.json.parseFromSlice(std.json.Value, a, body, .{});
            defer p.deinit();
            var prep: ?*mongrelkv.PreparedRequest = null;
            const rej = req_mod.prepareForRequest(a, p.value.object, &no_hmac_cfg, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
            try testing.expectEqual(@as(u32, 400), rej.code);
            try testing.expect(prep == null);
        }
    }

    // 10c. Hybrid envelope fingerprint verification (positive + negative constant-time check via mongrelkv.h).
    {
        const mhsp_raw = try readLocalFile(a, dir, "positive/mhsp_v2_int8_g32.mhsp");
        defer a.free(mhsp_raw);
        var env: mk.mk_hybrid_envelope_t = undefined;
        try testing.expectEqual(mk.MK_OK, mk.mk_hybrid_envelope_decode(mhsp_raw.ptr, mhsp_raw.len, &env));

        var vp: security.VerifiedPage = .{
            .bytes = mhsp_raw,
            .crc32 = security.computeCrc32(mhsp_raw),
            .sha256_hex = security.computeSha256Hex(mhsp_raw),
        };
        const qwen_geo: mongrelkv.ModelGeometry = .{ .arch = .qwen4_hybrid, .model_type = "qwen4_exp" };

        var ok_staged = try page_mod.stageVerifiedPage(a, &vp, &qwen_geo, .{
            .expected_model_fp = env.model_fingerprint,
            .expected_tokenizer_fp = env.tokenizer_fingerprint,
            .expected_adapter_fp = env.adapter_fingerprint,
            .expected_prefix_token_sha256 = env.prefix_token_sha256,
        });
        defer ok_staged.deinit();

        var bad_model = env.model_fingerprint;
        bad_model[0] ^= 0xff;
        try testing.expectError(error.HybridFingerprintMismatch, page_mod.stageVerifiedPage(a, &vp, &qwen_geo, .{
            .expected_model_fp = bad_model,
            .expected_tokenizer_fp = env.tokenizer_fingerprint,
        }));
    }

    // 10d. Unsigned client-supplied `mongrel_kv_manifest_json` MUST fail closed (cannot forge provenance without HMAC key),
    //      oversized manifest MUST fail closed, and `mongrel_kv_manifest_json` with disk `mongrel_kv_page` MUST fail closed.
    {
        const page_bytes = try readLocalFile(a, dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
        defer a.free(page_bytes);
        const enc_len = std.base64.standard.Encoder.calcSize(page_bytes.len);
        const b64_buf = try a.alloc(u8, enc_len);
        defer a.free(b64_buf);
        _ = std.base64.standard.Encoder.encode(b64_buf, page_bytes);

        const forged_sys_sha = security.computeSha256Hex("trusted system");
        const forged_manifest = try std.fmt.allocPrint(a, "{{\"system_prompt_sha256\":\"{s}\"}}", .{forged_sys_sha});
        defer a.free(forged_manifest);

        // Unsigned inline manifest rejected when server has NO HMAC key configured.
        try testing.expectError(error.UnsignedClientManifest, security.loadInlinePageBase64(a, b64_buf, forged_manifest, null, .{
            .allow_inline_pages = true,
            .expected_system_prompt_sha256 = &forged_sys_sha,
        }));

        // Oversized inline manifest rejected before decoding page.
        try testing.expectError(error.SizeLimitExceeded, security.loadInlinePageBase64(a, b64_buf, forged_manifest, null, .{
            .allow_inline_pages = true,
            .max_manifest_bytes = 8,
            .hmac_key = "some-key",
        }));

        // `mongrel_kv_manifest_json` paired with disk `mongrel_kv_page` -> HTTP 400.
        const disk_with_manifest = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"mongrel_kv_manifest_json\":\"{}\"}", .{});
        defer disk_with_manifest.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const no_hmac_cfg: mongrelkv.LaunchConfig = .{ .arena = .init(a), .allowed_dirs = &allowed };
        const rej = req_mod.prepareForRequest(a, disk_with_manifest.value.object, &no_hmac_cfg, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
        try testing.expect(prep == null);
    }

    // 10e. Non-text or malformed system prompt content blocks MUST fail closed (never silently hash as empty/partial text).
    {
        const malformed_bodies = [_][]const u8{
            "{\"system\":[{\"type\":\"text\",\"text\":\"ok\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AA==\"}}]}",
            "{\"system\":123}",
            "{\"instructions\":[\"not-an-object\"]}",
            "{\"messages\":[{\"role\":\"system\",\"content\":[{\"type\":\"input_file\",\"file_id\":\"f1\"}]}]}",
            "{\"messages\":[{\"role\":\"developer\",\"content\":42}]}",
        };
        for (malformed_bodies) |body| {
            const p = try std.json.parseFromSlice(std.json.Value, a, body, .{});
            defer p.deinit();
            try testing.expectError(error.MalformedSystemPrompt, req_mod.extractEffectiveSystemPrompt(a, p.value.object));
        }
    }

    // 11. Valid sparse global-only MKKV v2 page with pos_offset = 64 stages cleanly with non-zero isolation salt.
    {
        const no_hmac_cfg: mongrelkv.LaunchConfig = .{ .arena = .init(a), .allowed_dirs = &allowed };
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"mongrel_kv_pos_offset\":64,\"mongrel_kv_tenant_id\":\"tenant-a\"}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(req_mod.prepareForRequest(a, p.value.object, &no_hmac_cfg, &geo, null, false, false, &prep) == null);
        try testing.expect(prep != null);
        defer prep.?.deinit();
        try testing.expectEqual(@as(u32, 64), prep.?.staged.pos_offset);
        try testing.expectEqual(@as(u32, 4), prep.?.staged.n_tokens);
        try testing.expect(prep.?.staged.sparse_swa_compacted);
        try testing.expect(prep.?.staged.cache_variant != 0);
        try testing.expect(std.mem.startsWith(u8, &prep.?.staged.isolation_salt, "mongrelkv:"));
    }
}

test "mongrelkv extract+encode round-trip: MKKV v2, MHSP v2 rec8, and CHSP v2 rec8" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    // 1. MKKV v2 extract from live CpuReferenceCache -> encode -> re-stage -> verify parity.
    {
        const raw = try readLocalFile(a, dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
        defer a.free(raw);
        const geo = boltE4bGeometry();
        const sha = security.computeSha256Hex(raw);
        const crc = security.computeCrc32(raw);
        var vp: security.VerifiedPage = .{ .bytes = raw, .crc32 = crc, .sha256_hex = sha };
        var staged = try page_mod.stageVerifiedPage(a, &vp, &geo, .{ .strict_bolt_geometry = true });
        defer staged.deinit();

        var cache = try mongrelkv.CpuReferenceCache.init(a, 24);
        defer cache.deinit();
        try cache.hydrateAtomic(&staged, &sha, crc);

        const extracted = try cache.extractMkkv(a, 2, mk.MK_SCOPE_FA_5_11_17_23, .int4_g32, true, true);
        defer a.free(extracted);
        try testing.expectEqual(raw.len, extracted.len);

        const ex_sha = security.computeSha256Hex(extracted);
        const ex_crc = security.computeCrc32(extracted);
        var ex_vp: security.VerifiedPage = .{ .bytes = extracted, .crc32 = ex_crc, .sha256_hex = ex_sha };
        var restaged = try page_mod.stageVerifiedPage(a, &ex_vp, &geo, .{ .strict_bolt_geometry = true });
        defer restaged.deinit();
        try testing.expectEqual(@as(usize, 4), restaged.kv_layers.len);
        try testing.expectEqual(@as(u32, 4), restaged.n_tokens);
    }

    // 2. MHSP v2 rec8 (`int8_g32`) host encode -> parse -> stage -> hydrateAtomic round-trip.
    {
        const mhsp_raw = try readLocalFile(a, dir, "positive/mhsp_v2_int8_g32.mhsp");
        defer a.free(mhsp_raw);
        var orig_c: mk.mk_mhsp_page_t = undefined;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mhsp_decode(mhsp_raw.ptr, mhsp_raw.len, &orig_c));
        defer mk.mk_mhsp_page_free(&orig_c);

        const qwen_geo: mongrelkv.ModelGeometry = .{ .arch = .qwen4_hybrid, .model_type = "qwen4_exp" };
        var vp: security.VerifiedPage = .{
            .bytes = mhsp_raw,
            .crc32 = security.computeCrc32(mhsp_raw),
            .sha256_hex = security.computeSha256Hex(mhsp_raw),
        };
        var staged = try page_mod.stageVerifiedPage(a, &vp, &qwen_geo, .{});
        defer staged.deinit();

        const encoded = try page_mod.encodeMhspFromHost(a, .{
            .meta = .{
                .n_pos = orig_c.envelope.n_pos,
                .tmax = orig_c.envelope.tmax,
                .model_fingerprint = orig_c.envelope.model_fingerprint,
                .tokenizer_fingerprint = orig_c.envelope.tokenizer_fingerprint,
                .adapter_fingerprint = orig_c.envelope.adapter_fingerprint,
                .prefix_token_sha256 = orig_c.envelope.prefix_token_sha256,
                .recurrent_quant = .int8_g32,
                .kv_type = @fromBackingInt(@intCast(orig_c.header.kv_type)),
            },
            .header = orig_c.header,
            .kv_layers = staged.kv_layers,
            .qsa_indexers = staged.qsa_indexers,
            .recurrent_layers = staged.recurrent_layers,
            .ple_conv_f32 = staged.ple_conv_f32,
            .tok_hist = staged.tok_hist,
            .last_h_nextn_f32 = staged.last_h_nextn_f32,
        });
        defer a.free(encoded);
        try testing.expect(encoded.len > mk.MK_HYBRID_ENVELOPE_BYTES);

        var ex_vp: security.VerifiedPage = .{
            .bytes = encoded,
            .crc32 = security.computeCrc32(encoded),
            .sha256_hex = security.computeSha256Hex(encoded),
        };
        var restaged = try page_mod.stageVerifiedPage(a, &ex_vp, &qwen_geo, .{});
        defer restaged.deinit();
        try testing.expectEqual(page_mod.PageFormat.mhsp, restaged.format);
        try testing.expectEqual(@as(u16, 2), restaged.version);
        try testing.expectEqual(staged.kv_layers.len, restaged.kv_layers.len);
        try testing.expectEqual(staged.recurrent_layers.len, restaged.recurrent_layers.len);
    }

    // 3. CHSP v2 rec8 (`int8_g32`) host encode -> parse -> stage -> hydrateAtomic round-trip.
    {
        const chsp_raw = try readLocalFile(a, dir, "positive/chsp_v2_int8_g32.chsp");
        defer a.free(chsp_raw);
        var orig_c: mk.mk_chsp_page_t = undefined;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_chsp_decode(chsp_raw.ptr, chsp_raw.len, &orig_c));
        defer mk.mk_chsp_page_free(&orig_c);

        const cascade_geo: mongrelkv.ModelGeometry = .{ .arch = .nemotron_h_cascade, .model_type = "nemotron_h" };
        var vp: security.VerifiedPage = .{
            .bytes = chsp_raw,
            .crc32 = security.computeCrc32(chsp_raw),
            .sha256_hex = security.computeSha256Hex(chsp_raw),
        };
        var staged = try page_mod.stageVerifiedPage(a, &vp, &cascade_geo, .{});
        defer staged.deinit();

        const pos_contract = if (orig_c.header.position_contract != null) orig_c.header.position_contract[0..orig_c.header.position_contract_len] else "";
        const layer_pattern = if (orig_c.header.layer_pattern != null) orig_c.header.layer_pattern[0..orig_c.header.layer_pattern_len] else "";
        const encoded = try page_mod.encodeChspFromHost(a, .{
            .meta = .{
                .n_pos = orig_c.envelope.n_pos,
                .tmax = orig_c.envelope.tmax,
                .model_fingerprint = orig_c.envelope.model_fingerprint,
                .tokenizer_fingerprint = orig_c.envelope.tokenizer_fingerprint,
                .adapter_fingerprint = orig_c.envelope.adapter_fingerprint,
                .prefix_token_sha256 = orig_c.envelope.prefix_token_sha256,
                .recurrent_quant = .int8_g32,
                .kv_type = @fromBackingInt(@intCast(orig_c.header.kv_type)),
            },
            .header = orig_c.header,
            .position_contract = pos_contract,
            .layer_pattern = layer_pattern,
            .recurrent_layers = staged.recurrent_layers,
            .kv_layers = staged.kv_layers,
            .last_hidden_f32 = staged.last_hidden_f32,
        });
        defer a.free(encoded);
        try testing.expectEqual(chsp_raw.len, encoded.len);

        var ex_vp: security.VerifiedPage = .{
            .bytes = encoded,
            .crc32 = security.computeCrc32(encoded),
            .sha256_hex = security.computeSha256Hex(encoded),
        };
        var restaged = try page_mod.stageVerifiedPage(a, &ex_vp, &cascade_geo, .{});
        defer restaged.deinit();
        try testing.expectEqual(page_mod.PageFormat.chsp, restaged.format);
        try testing.expectEqual(@as(u16, 2), restaged.version);
        try testing.expectEqual(@as(u32, 0), restaged.chsp_rope_dim);
        try testing.expectEqual(staged.recurrent_layers.len, restaged.recurrent_layers.len);
        try testing.expectEqual(staged.kv_layers.len, restaged.kv_layers.len);
    }
}

test "mongrelkv security & geometry hardening: capabilities, full-global/all-or-zero SWA, looped Qwen4, completions system_prompt, thinking bypasses" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    // 1. Dynamic capabilities (Bolt Gemma4, Qwen4, Cascade 3, generic 8-layer Transformer, looped Qwen4).
    {
        const bolt_caps = page_mod.describeCapabilities(&boltE4bGeometry());
        try testing.expect(bolt_caps.supports_mkkv and !bolt_caps.supports_mhsp and !bolt_caps.supports_chsp);
        try testing.expect(bolt_caps.supports_inject and bolt_caps.supports_extract);
        try testing.expectEqual(@as(u32, 24), bolt_caps.concrete_layers);
        try testing.expectEqual(@as(u32, 4), bolt_caps.global_attn_layers);
        try testing.expectEqual(@as(u32, 20), bolt_caps.sliding_attn_layers);

        const qwen_layers = [_]page_mod.LayerSpec{ .{ .kind = .gdn }, .{ .kind = .full } };
        const qwen_geo: mongrelkv.ModelGeometry = .{ .arch = .qwen4_hybrid, .num_hidden_layers = 2, .layers = &qwen_layers, .ple_conv_k = 3 };
        const qwen_caps = page_mod.describeCapabilities(&qwen_geo);
        try testing.expect(!qwen_caps.supports_mkkv and qwen_caps.supports_mhsp and !qwen_caps.supports_chsp);
        try testing.expectEqual(@as(u32, 1), qwen_caps.gdn_layers);
        try testing.expectEqual(@as(u32, 1), qwen_caps.global_attn_layers);

        var looped_qwen = qwen_geo;
        looped_qwen.is_looped = true;
        const looped_caps = page_mod.describeCapabilities(&looped_qwen);
        try testing.expect(!looped_caps.supports_mhsp and !looped_caps.supports_inject);

        const cascade_layers = [_]page_mod.LayerSpec{ .{ .kind = .mamba2 }, .{ .kind = .mamba2 }, .{ .kind = .full } };
        const cascade_geo: mongrelkv.ModelGeometry = .{ .arch = .nemotron_h_cascade, .num_hidden_layers = 3, .layers = &cascade_layers };
        const cascade_caps = page_mod.describeCapabilities(&cascade_geo);
        try testing.expect(!cascade_caps.supports_mkkv and !cascade_caps.supports_mhsp and cascade_caps.supports_chsp);
        try testing.expectEqual(@as(u32, 2), cascade_caps.mamba2_layers);
        try testing.expectEqual(@as(u32, 1), cascade_caps.global_attn_layers);
    }

    // 2. Partial SWA scope (`fa_plus_22`: 4 global + 1 SWA out of 20 SWA) MUST fail closed on all-or-zero SWA coverage!
    {
        const raw_local = try readLocalFile(a, dir, "positive/mkkv_v1_fa_plus_22_int4.mkkv");
        defer a.free(raw_local);
        var vp_local: security.VerifiedPage = .{
            .bytes = raw_local,
            .crc32 = security.computeCrc32(raw_local),
            .sha256_hex = security.computeSha256Hex(raw_local),
        };
        const geo = boltE4bGeometry();
        try testing.expectError(error.GeometryMismatch, page_mod.stageVerifiedPage(a, &vp_local, &geo, .{}));
    }

    // 3. Partial global coverage (42-layer model with 0 kv-shared layers -> 7 globals, page only has 4) MUST fail closed!
    {
        const raw = try readLocalFile(a, dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
        defer a.free(raw);
        var vp: security.VerifiedPage = .{
            .bytes = raw,
            .crc32 = security.computeCrc32(raw),
            .sha256_hex = security.computeSha256Hex(raw),
        };
        var partial_geo = boltE4bGeometry();
        partial_geo.num_kv_shared_layers = 0; // 7 globals (5,11,17,23,29,35,41) vs 4 in page
        try testing.expectError(error.GeometryMismatch, page_mod.stageVerifiedPage(a, &vp, &partial_geo, .{}));
    }

    // 4. Looped Qwen4 MUST fail closed on MHSP staging.
    {
        const mhsp_raw = try readLocalFile(a, dir, "positive/mhsp_v2_int8_g32.mhsp");
        defer a.free(mhsp_raw);
        var vp: security.VerifiedPage = .{
            .bytes = mhsp_raw,
            .crc32 = security.computeCrc32(mhsp_raw),
            .sha256_hex = security.computeSha256Hex(mhsp_raw),
        };
        const looped_geo: mongrelkv.ModelGeometry = .{ .arch = .qwen4_hybrid, .is_looped = true };
        try testing.expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &vp, &looped_geo, .{}));
    }

    // 5. `/v1/completions` MUST unconditionally reject `system_prompt_sha256` (even when it equals `sha256("")`)!
    {
        const pos_dir = try std.fmt.allocPrint(a, "{s}/positive", .{dir});
        defer a.free(pos_dir);
        const sec_dir = try std.fmt.allocPrint(a, "{s}/security", .{dir});
        defer a.free(sec_dir);
        const allowed = [_][]const u8{ sec_dir, pos_dir };
        const key_copy = try a.dupe(u8, "mongrelkv-conformance-bundle-key");
        defer a.free(key_copy);
        const lcfg: mongrelkv.LaunchConfig = .{ .arena = .init(a), .allowed_dirs = &allowed, .hmac_key = key_copy };
        const geo = boltE4bGeometry();

        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"bound_page.mkkv\",\"prompt\":\"hello\"}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = mongrelkv.request.prepareForRequestWithEndpoint(a, p.value.object, &lcfg, &geo, sec_dir, false, false, true, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
        try testing.expect(prep == null);

        // Even explicit `sha256("")` on `/v1/completions` must fail closed!
        const empty_sha = security.computeSha256Hex("");
        const body_empty = try std.fmt.allocPrint(a, "{{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"mongrel_kv_system_prompt_sha256\":\"{s}\"}}", .{empty_sha});
        defer a.free(body_empty);
        const p2 = try std.json.parseFromSlice(std.json.Value, a, body_empty, .{});
        defer p2.deinit();
        const no_hmac: mongrelkv.LaunchConfig = .{ .arena = .init(a), .allowed_dirs = &allowed };
        const rej2 = mongrelkv.request.prepareForRequestWithEndpoint(a, p2.value.object, &no_hmac, &geo, null, false, false, true, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej2.code);
        try testing.expect(prep == null);
    }

    // 6. All thinking / reasoning / effort / budget / output_config / preserve_thinking bypasses MUST fail closed!
    {
        const pos_dir = try std.fmt.allocPrint(a, "{s}/positive", .{dir});
        defer a.free(pos_dir);
        const allowed = [_][]const u8{pos_dir};
        const no_hmac: mongrelkv.LaunchConfig = .{ .arena = .init(a), .allowed_dirs = &allowed };
        const geo = boltE4bGeometry();
        const bypasses = [_][]const u8{
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":{}}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":{\"type\":\"disabled\",\"budget_tokens\":1024}}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":{}}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":{\"effort\":\"low\"}}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":{\"enabled\":true}}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":{\"budget_tokens\":512}}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"output_config\":{\"effort\":\"high\"}}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning_effort\":\"medium\"}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"effort\":\"low\"}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking_budget_tokens\":256}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"preserve_thinking\":true}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":\"not-an-object\"}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"effort_name\":\"high\"}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking_mode\":\"enabled\"}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning_budget_tokens\":256}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"output_config\":{\"thinking\":{\"type\":\"enabled\"}}}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"thinking\":true}}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"reasoning\":true}}",
            "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"thinking_mode\":\"enabled\"}}",
        };
        for (bypasses) |body| {
            const p = try std.json.parseFromSlice(std.json.Value, a, body, .{});
            defer p.deinit();
            var prep: ?*mongrelkv.PreparedRequest = null;
            const rej = mongrelkv.request.prepareForRequest(a, p.value.object, &no_hmac, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
            try testing.expectEqual(@as(u32, 400), rej.code);
            try testing.expect(prep == null);
        }

        // Responses API: instructions + input developer/system items with input_text blocks combine cleanly.
        const resp_p = try std.json.parseFromSlice(std.json.Value, a, "{\"instructions\":\"Top rule\",\"input\":[{\"role\":\"developer\",\"content\":[{\"type\":\"input_text\",\"text\":\"Inner rule\"}]},{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
        defer resp_p.deinit();
        const extracted_sys = try mongrelkv.request.extractEffectiveSystemPrompt(a, resp_p.value.object);
        defer a.free(extracted_sys);
        try testing.expectEqualStrings("Top rule\nInner rule", extracted_sys);

        // Prefix-cache salt normalizes uppercase/whitespace system_prompt_sha256 & base_fingerprint identically to mk_derive_cache_salt.
        const pages = [_][]const u8{"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"};
        const s_norm = security.computePrefixCacheIsolationSalt("t1", &pages, "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc", 4);
        const s_upper = security.computePrefixCacheIsolationSalt("t1", &pages, " BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB ", " CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC ", 4);
        try testing.expectEqualStrings(&s_norm, &s_upper);
    }

    // 7. Asymmetric per-layer `n_kv_heads` (e.g. Gemma 4 26B/31B sliding=8, global=2) & per-layer NoPE (`rope_style=.none`).
    {
        const raw = try readLocalFile(a, dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
        var asym_layers: [24]mongrelkv.LayerSpec = undefined;
        for (0..24) |i| {
            const is_g = (i == 5 or i == 11 or i == 17 or i == 23);
            asym_layers[i] = .{
                .kind = if (is_g) .full else .sliding,
                .head_dim = if (is_g) 512 else 256,
                .n_kv_heads = if (is_g) 2 else 8,
                .rope_dim = 0,
                .rope_base = 1_000_000.0,
                .rope_style = .none,
            };
        }
        const asym_geo: mongrelkv.ModelGeometry = .{
            .arch = .standard_or_gemma,
            .model_type = "gemma4_text",
            .num_hidden_layers = 24,
            .max_context = 131072,
            .n_kv_heads = 8, // sliding head count != global (2)
            .head_dim = 256,
            .global_head_dim = 512,
            .has_sliding_window = true,
            .sliding_window = 512,
            .layers = &asym_layers,
        };
        var verified = try security.verifyPageAndManifest(a, raw, null, null, .{});
        defer verified.deinit(a);
        var s0 = try mongrelkv.page.stageVerifiedPage(a, &verified, &asym_geo, .{ .pos_offset = 0 });
        defer s0.deinit();
        var s16 = try mongrelkv.page.stageVerifiedPage(a, &verified, &asym_geo, .{ .pos_offset = 16 });
        defer s16.deinit();
        try testing.expectEqual(@as(usize, 4), s0.kv_layers.len);
        // NoPE layers (`rope_style == .none`) keep keys bit-identical even with `pos_offset = 16`.
        for (s0.kv_layers, s16.kv_layers) |l0, l16| {
            try testing.expectEqualSlices(u16, l0.k_bhtd_bf16, l16.k_bhtd_bf16);
            try testing.expectEqualSlices(u16, l0.v_bhtd_bf16, l16.v_bhtd_bf16);
        }
        // Mismatched global `n_kv_heads = 4` vs page `n_kv_heads = 2` MUST fail closed!
        asym_layers[5].n_kv_heads = 4;
        try testing.expectError(error.GeometryMismatch, mongrelkv.page.stageVerifiedPage(a, &verified, &asym_geo, .{ .pos_offset = 0 }));
    }
}

fn buildScope8Bf16TestWire(
    a: std.mem.Allocator,
    ver: u16,
    nkv: u16,
    ntok: u32,
    lids: []const u16,
    hd: u16,
    v1_is_glob: u8,
) ![]u8 {
    const dlen: u32 = ntok * @as(u32, nkv) * @as(u32, hd) * 2;
    const desc_len: usize = if (ver == 1) 22 else 24;
    const total = 20 + lids.len * (desc_len + 2 * @as(usize, dlen));
    const buf = try a.alloc(u8, total);
    var p: usize = 0;
    @memcpy(buf[p .. p + 4], "MKKV");
    p += 4;
    std.mem.writeInt(u16, buf[p..][0..2], ver, .little);
    p += 2;
    buf[p] = 8;
    p += 1;
    buf[p] = if (ver == 1) 0 else 0xFF;
    p += 1;
    std.mem.writeInt(u16, buf[p..][0..2], 0, .little);
    p += 2;
    std.mem.writeInt(u16, buf[p..][0..2], nkv, .little);
    p += 2;
    std.mem.writeInt(u32, buf[p..][0..4], ntok, .little);
    p += 4;
    std.mem.writeInt(u16, buf[p..][0..2], @intCast(lids.len), .little);
    p += 2;
    std.mem.writeInt(u16, buf[p..][0..2], 0, .little);
    p += 2;
    for (lids) |lid| {
        std.mem.writeInt(u16, buf[p..][0..2], lid, .little);
        p += 2;
        std.mem.writeInt(u16, buf[p..][0..2], hd, .little);
        p += 2;
        if (ver == 1) {
            buf[p] = v1_is_glob;
            buf[p + 1] = 0;
            p += 2;
        } else {
            buf[p] = 1;
            buf[p + 1] = 0;
            buf[p + 2] = 0;
            buf[p + 3] = 0;
            p += 4;
        }
        std.mem.writeInt(u32, buf[p..][0..4], dlen, .little);
        p += 4;
        std.mem.writeInt(u32, buf[p..][0..4], dlen, .little);
        p += 4;
        std.mem.writeInt(u32, buf[p..][0..4], 0, .little);
        p += 4;
        std.mem.writeInt(u32, buf[p..][0..4], 0, .little);
        p += 4;
        var bi: usize = 0;
        while (bi < 2 * @as(usize, dlen)) : (bi += 2) {
            buf[p + bi] = 0x80;
            buf[p + bi + 1] = 0x3F;
        }
        p += 2 * @as(usize, dlen);
    }
    return buf;
}

test "gemma4 30L/60L/E2B scope_id=8 generic_global and 24L fail-closed" {
    const a = testing.allocator;

    const geo30: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .model_type = "gemma4",
        .num_hidden_layers = 30,
        .max_context = 131072,
        .n_kv_heads = 8,
        .global_n_kv_heads = 2,
        .head_dim = 256,
        .global_head_dim = 512,
        .has_sliding_window = true,
        .sliding_window = 512,
        .sliding_window_pattern = 6,
        .rope_proportional = true,
    };
    const w30 = try buildScope8Bf16TestWire(a, 2, 2, 4, &.{ 5, 11, 17, 23, 29 }, 512, 1);
    var vp30 = try security.verifyPageAndManifest(a, w30, null, null, .{});
    defer vp30.deinit(a);
    var st30 = try page_mod.stageVerifiedPage(a, &vp30, &geo30, .{ .pos_offset = 16 });
    defer st30.deinit();
    try testing.expectEqual(@as(usize, 5), st30.kv_layers.len);
    try testing.expectError(error.GeometryMismatch, page_mod.stageVerifiedPage(a, &vp30, &geo30, .{ .strict_bolt_geometry = true }));

    // 24L page missing layer 29 MUST fail closed on 30L!
    const w24 = try buildScope8Bf16TestWire(a, 2, 2, 4, &.{ 5, 11, 17, 23 }, 512, 1);
    var vp24 = try security.verifyPageAndManifest(a, w24, null, null, .{});
    defer vp24.deinit(a);
    try testing.expectError(error.GeometryMismatch, page_mod.stageVerifiedPage(a, &vp24, &geo30, .{}));

    // Gemma 4 60L (4 global / 16 SWA KV heads)
    const geo60: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .model_type = "gemma4",
        .num_hidden_layers = 60,
        .max_context = 131072,
        .n_kv_heads = 16,
        .global_n_kv_heads = 4,
        .head_dim = 256,
        .global_head_dim = 512,
        .has_sliding_window = true,
        .sliding_window = 512,
        .sliding_window_pattern = 6,
        .rope_proportional = true,
    };
    const w60 = try buildScope8Bf16TestWire(a, 1, 4, 2, &.{ 5, 11, 17, 23, 29, 35, 41, 47, 53, 59 }, 512, 1);
    var vp60 = try security.verifyPageAndManifest(a, w60, null, null, .{});
    defer vp60.deinit(a);
    var st60 = try page_mod.stageVerifiedPage(a, &vp60, &geo60, .{});
    defer st60.deinit();
    try testing.expectEqual(@as(usize, 10), st60.kv_layers.len);

    // Gemma 4 E2B ([4,9,14], 1 global KV head, 35 total / 20 shared = 15 concrete)
    const geo_e2b: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .model_type = "gemma4",
        .num_hidden_layers = 35,
        .num_kv_shared_layers = 20,
        .max_context = 131072,
        .n_kv_heads = 4,
        .global_n_kv_heads = 1,
        .head_dim = 256,
        .global_head_dim = 512,
        .has_sliding_window = true,
        .sliding_window = 512,
        .sliding_window_pattern = 5,
        .rope_proportional = true,
    };
    const w_e2b = try buildScope8Bf16TestWire(a, 2, 1, 3, &.{ 4, 9, 14 }, 512, 1);
    var vp_e2b = try security.verifyPageAndManifest(a, w_e2b, null, null, .{});
    defer vp_e2b.deinit(a);
    var st_e2b = try page_mod.stageVerifiedPage(a, &vp_e2b, &geo_e2b, .{});
    defer st_e2b.deinit();
    try testing.expectEqual(@as(usize, 3), st_e2b.kv_layers.len);

    // Negatives
    const bad_nonasc = try buildScope8Bf16TestWire(a, 2, 2, 1, &.{ 11, 5 }, 64, 1);
    const bad_v1loc = try buildScope8Bf16TestWire(a, 1, 2, 1, &.{ 5, 11 }, 64, 0);
    const bad_empty = try buildScope8Bf16TestWire(a, 2, 2, 1, &.{}, 64, 1);
    var lids65: [65]u16 = undefined;
    for (0..65) |i| lids65[i] = @intCast(i);
    const bad_65 = try buildScope8Bf16TestWire(a, 2, 1, 1, &lids65, 32, 1);
    for ([_][]u8{ bad_nonasc, bad_v1loc, bad_empty, bad_65 }) |bad| {
        var vp_bad = try security.verifyPageAndManifest(a, bad, null, null, .{});
        defer vp_bad.deinit(a);
        try testing.expect(if (page_mod.stageVerifiedPage(a, &vp_bad, &geo30, .{})) |_| false else |_| true);
    }
}

test "mongrelkv temporal validity: valid_from_ts and valid_to_ts bounds fail closed" {
    const a = testing.allocator;
    const raw = try buildScope8Bf16TestWire(a, 2, 2, 2, &.{ 0, 1 }, 32, 1);
    defer a.free(raw);
    const sha = security.computeSha256Hex(raw);
    const crc = security.computeCrc32(raw);

    const m_window =
        "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[0,0]," ++
        "\"policy_generation\":0,\"transaction_generation\":0,\"valid_from_ts\":1700000000,\"valid_to_ts\":1700003600," ++
        "\"content_hash\":\"\",\"source_byte_ranges\":[],\"tokenizer_fingerprint\":\"\",\"token_ids\":[]," ++
        "\"byte_token_map\":[],\"embedder_fingerprint\":\"\",\"representation_kind\":\"\",\"model_fingerprint\":\"\"," ++
        "\"adapter_fingerprint\":null,\"layer_set\":[],\"shape\":[],\"dtype\":\"\",\"quantization\":\"\"," ++
        "\"position_contract\":\"\",\"payload_reference\":\"\",\"checksum\":\"\"}";

    // Before valid_from_ts -> rejected
    try testing.expectError(
        error.ExpiredOrNotYetValid,
        security.verifyPageAndManifest(a, raw, m_window, null, .{ .current_unix_ts = 1699999999 }),
    );
    // After valid_to_ts -> rejected
    try testing.expectError(
        error.ExpiredOrNotYetValid,
        security.verifyPageAndManifest(a, raw, m_window, null, .{ .current_unix_ts = 1700003601 }),
    );
    // Inclusive boundary checks -> accepted
    {
        var vp_lo = try security.verifyPageAndManifest(a, try a.dupe(u8, raw), m_window, null, .{ .current_unix_ts = 1700000000 });
        defer vp_lo.deinit(a);
        try testing.expectEqual(@as(i64, 1700000000), vp_lo.valid_from_ts);
        try testing.expectEqual(@as(i64, 1700003600), vp_lo.valid_to_ts);
    }
    {
        var vp_hi = try security.verifyPageAndManifest(a, try a.dupe(u8, raw), m_window, null, .{ .current_unix_ts = 1700003600 });
        defer vp_hi.deinit(a);
    }
    // Inverted window (valid_from_ts > valid_to_ts) -> rejected
    const m_inv =
        "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[0,0]," ++
        "\"policy_generation\":0,\"transaction_generation\":0,\"valid_from_ts\":2000,\"valid_to_ts\":1000," ++
        "\"content_hash\":\"\",\"source_byte_ranges\":[],\"tokenizer_fingerprint\":\"\",\"token_ids\":[]," ++
        "\"byte_token_map\":[],\"embedder_fingerprint\":\"\",\"representation_kind\":\"\",\"model_fingerprint\":\"\"," ++
        "\"adapter_fingerprint\":null,\"layer_set\":[],\"shape\":[],\"dtype\":\"\",\"quantization\":\"\"," ++
        "\"position_contract\":\"\",\"payload_reference\":\"\",\"checksum\":\"\"}";
    try testing.expectError(
        error.ExpiredOrNotYetValid,
        security.verifyPageAndManifest(a, raw, m_inv, null, .{ .current_unix_ts = 1500 }),
    );
    // Expired against real wall clock when current_unix_ts is omitted -> rejected
    try testing.expectError(
        error.ExpiredOrNotYetValid,
        security.verifyPageAndManifest(a, raw, m_window, null, .{}),
    );
    _ = sha;
    _ = crc;
}

test "mongrelkv transactional rollback: mid-loop KV layer failure leaves cache unchanged from both 0 and pos_offset > 0" {
    const a = testing.allocator;
    var layers = [_]mongrelkv.LayerSpec{
        .{ .kind = .full, .head_dim = 32, .n_kv_heads = 2, .rope_dim = 32, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = 32, .n_kv_heads = 2, .rope_dim = 32, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = 32, .n_kv_heads = 2, .rope_dim = 32, .rope_base = 10000.0, .rope_style = .neox },
    };
    const geo: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .model_type = "llama",
        .num_hidden_layers = 3,
        .max_context = 4096,
        .n_kv_heads = 2,
        .head_dim = 32,
        .layers = &layers,
    };

    const raw = try buildScope8Bf16TestWire(a, 2, 2, 4, &.{ 0, 1, 2 }, 32, 1);
    defer a.free(raw);
    const sha = security.computeSha256Hex(raw);
    const crc = security.computeCrc32(raw);
    var vp: security.VerifiedPage = .{ .bytes = raw, .crc32 = crc, .sha256_hex = sha };

    // Case 1: failure on layer 2 from empty cache (pos_offset == 0) scrubs layers 0 and 1 cleanly.
    var staged0 = try page_mod.stageVerifiedPage(a, &vp, &geo, .{ .pos_offset = 0 });
    defer staged0.deinit();
    var cache0 = try mongrelkv.CpuReferenceCache.init(a, 3);
    defer cache0.deinit();
    cache0.fail_kv_layer_index = 2;
    try testing.expectError(error.OutOfMemory, cache0.hydrateAtomic(&staged0, &sha, crc));
    try testing.expectEqual(@as(u32, 0), cache0.step);
    for (0..3) |li| {
        try testing.expect(!cache0.layers[li].initialized);
        try testing.expectEqual(@as(u32, 0), cache0.layers[li].offset);
        try testing.expectEqual(@as(usize, 0), cache0.layers[li].k_bhtd.items.len);
    }

    // Case 2: failure on layer 2 from pre-populated prefix (pos_offset == 2) preserves [0..2) bit-identically!
    var staged2 = try page_mod.stageVerifiedPage(a, &vp, &geo, .{ .pos_offset = 2 });
    defer staged2.deinit();
    var cache2 = try mongrelkv.CpuReferenceCache.init(a, 3);
    defer cache2.deinit();
    var pref_k: [2 * 2 * 32]f32 = undefined;
    var pref_v: [2 * 2 * 32]f32 = undefined;
    for (0..pref_k.len) |idx| {
        pref_k[idx] = @as(f32, @floatFromInt(idx % 17)) * 0.25;
        pref_v[idx] = @as(f32, @floatFromInt((idx + 5) % 19)) * -0.125;
    }
    for (0..3) |li| {
        try cache2.layers[li].appendBhtd(a, 2, 2, 32, &pref_k, &pref_v);
    }
    cache2.step = 2;
    cache2.fail_kv_layer_index = 2;
    try testing.expectError(error.OutOfMemory, cache2.hydrateAtomic(&staged2, &sha, crc));
    try testing.expectEqual(@as(u32, 2), cache2.step);
    for (0..3) |li| {
        try testing.expect(cache2.layers[li].initialized);
        try testing.expectEqual(@as(u32, 2), cache2.layers[li].offset);
        try testing.expectEqualSlices(f32, &pref_k, cache2.layers[li].k_bhtd.items);
        try testing.expectEqualSlices(f32, &pref_v, cache2.layers[li].v_bhtd.items);
    }
}

test "mongrelkv pure-GQA partial-overlap slice-injection preserves exact RoPE delta_pos and isolates salted keys" {
    const a = testing.allocator;
    var layers = [_]mongrelkv.LayerSpec{
        .{ .kind = .full, .head_dim = 32, .n_kv_heads = 2, .rope_dim = 32, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = 32, .n_kv_heads = 2, .rope_dim = 32, .rope_base = 10000.0, .rope_style = .neox },
    };
    const pure_geo: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .model_type = "llama",
        .num_hidden_layers = 2,
        .max_context = 4096,
        .n_kv_heads = 2,
        .head_dim = 32,
        .layers = &layers,
    };

    // Build a 6-token pure-GQA scope-8 wire page with distinct BF16 values per token/dim.
    const nh: usize = 2;
    const nt: usize = 6;
    const hd: usize = 32;
    const wire = try buildScope8Bf16TestWire(a, 2, nh, nt, &.{ 0, 1 }, hd, 1);
    defer a.free(wire);
    // Perturb payload bytes with varied finite BF16 values so RoPE rotation distinguishes every position.
    const dlen: usize = nt * nh * hd * 2;
    for (0..2) |li| {
        const base = 20 + li * (24 + 2 * dlen) + 24;
        for (0..(2 * nt * nh * hd)) |idx| {
            const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((idx + li * 7) % 29)) - 14)) * 0.125;
            const bits = try mongrelkv.f32ToBf16RneFinite(val);
            std.mem.writeInt(u16, wire[base + idx * 2 ..][0..2], bits, .little);
        }
    }
    const sha = security.computeSha256Hex(wire);
    const crc = security.computeCrc32(wire);

    // Stage with captured_token_origin = 4 and pos_offset = 10 -> delta_pos = +6.
    var vp: security.VerifiedPage = .{ .bytes = wire, .crc32 = crc, .sha256_hex = sha, .captured_token_origin = 4 };
    var staged = try page_mod.stageVerifiedPage(a, &vp, &pure_geo, .{ .pos_offset = 10, .tenant_id = "tenant-a" });
    defer staged.deinit();
    try testing.expect(staged.isCompletePureAttentionMkkv());

    // Reference: full hydration from prefix of 10 tokens.
    var full_cache = try mongrelkv.CpuReferenceCache.init(a, 2);
    defer full_cache.deinit();
    const pref_k = try a.alloc(f32, nh * 10 * hd);
    defer a.free(pref_k);
    const pref_v = try a.alloc(f32, nh * 10 * hd);
    defer a.free(pref_v);
    @memset(pref_k, 0.5);
    @memset(pref_v, -0.25);
    for (0..2) |li| try full_cache.layers[li].appendBhtd(a, nh, 10, hd, pref_k, pref_v);
    full_cache.step = 10;
    try full_cache.hydrateAtomic(&staged, &sha, crc);
    try testing.expectEqual(@as(u32, 16), full_cache.step);

    // Partial-overlap cache: already holds [0..13) (10 prefix + first 3 tokens of the rebased page).
    var partial_cache = try mongrelkv.CpuReferenceCache.init(a, 2);
    defer partial_cache.deinit();
    for (0..2) |li| {
        const sub_k = try a.alloc(f32, nh * 13 * hd);
        defer a.free(sub_k);
        const sub_v = try a.alloc(f32, nh * 13 * hd);
        defer a.free(sub_v);
        for (0..nh) |h| {
            const src_off = h * 16 * hd;
            const dst_off = h * 13 * hd;
            @memcpy(sub_k[dst_off .. dst_off + 13 * hd], full_cache.layers[li].k_bhtd.items[src_off .. src_off + 13 * hd]);
            @memcpy(sub_v[dst_off .. dst_off + 13 * hd], full_cache.layers[li].v_bhtd.items[src_off .. src_off + 13 * hd]);
        }
        try partial_cache.layers[li].appendBhtd(a, nh, 13, hd, sub_k, sub_v);
    }
    partial_cache.step = 13;

    const plan = try staged.slicePlan(13);
    try testing.expectEqual(mongrelkv.SlicePlan.Kind.partial_slice, plan.kind);
    try testing.expectEqual(@as(u32, 3), plan.kv_slice_start);
    try testing.expectEqual(@as(u32, 3), plan.kv_slice_len);
    try testing.expectEqual(@as(u32, 16), plan.final_hydrated_end);

    const written = try partial_cache.hydrateSliceAtomic(&staged, &sha, crc);
    try testing.expectEqual(@as(u32, 3), written);
    try testing.expectEqual(@as(u32, 16), partial_cache.step);
    for (0..2) |li| {
        try testing.expectEqualSlices(f32, full_cache.layers[li].k_bhtd.items, partial_cache.layers[li].k_bhtd.items);
        try testing.expectEqualSlices(f32, full_cache.layers[li].v_bhtd.items, partial_cache.layers[li].v_bhtd.items);
    }

    // Already-covered (step >= 16) performs zero writes.
    const written_noop = try partial_cache.hydrateSliceAtomic(&staged, &sha, crc);
    try testing.expectEqual(@as(u32, 0), written_noop);

    // Sparse-SWA page MUST fail closed on partial overlap.
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);
    const swa_raw = try readLocalFile(a, dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    defer a.free(swa_raw);
    var swa_vp: security.VerifiedPage = .{
        .bytes = swa_raw,
        .crc32 = security.computeCrc32(swa_raw),
        .sha256_hex = security.computeSha256Hex(swa_raw),
    };
    const bolt_geo = boltE4bGeometry();
    var swa_staged = try page_mod.stageVerifiedPage(a, &swa_vp, &bolt_geo, .{ .pos_offset = 0, .strict_bolt_geometry = true });
    defer swa_staged.deinit();
    try testing.expect(!swa_staged.isCompletePureAttentionMkkv());
    try testing.expectError(error.UnsupportedPosOffset, swa_staged.slicePlan(2));

    // Salted prefix key construction & isolation.
    const prompt = [_]u32{ 10, 20, 30, 40, 50 };
    const k1 = try mongrelkv.buildSaltedPrefixKey(a, &prompt, 2, 3, &sha);
    defer a.free(k1);
    try testing.expectEqual(@as(usize, 8), k1.len);
    try testing.expectEqualSlices(u32, &.{ 10, 20 }, k1[0..2]);
    try testing.expectEqualSlices(u32, &.{ 30, 40, 50 }, k1[5..8]);
    try testing.expect(k1[2] == k1[3] and k1[3] == k1[4] and (k1[2] & 0xF000_0000) == 0xF000_0000);
    var other_sha = sha;
    other_sha[0] = if (other_sha[0] == 'a') 'b' else 'a';
    const k2 = try mongrelkv.buildSaltedPrefixKey(a, &prompt, 2, 3, &other_sha);
    defer a.free(k2);
    try testing.expect(k1[2] != k2[2]);
}

test "mongrelkv base_fingerprint cache reads disk once per model dir and invalidates cleanly" {
    const a = testing.allocator;
    mongrelkv.clearBaseFingerprintCache();
    defer mongrelkv.clearBaseFingerprintCache();

    const tmp_dir = "/tmp/mlx_serve_mk_bfp_test";
    _ = std.c.mkdir(tmp_dir, 0o755);
    const fp_path = "/tmp/mlx_serve_mk_bfp_test/mindfall_base_fingerprint.json";
    {
        const fd = std.c.open(fp_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        const body = "{\"vo_basis_sha256\":\"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\",\"is_oscar_rv_folded\":true}";
        try testing.expectEqual(@as(isize, @intCast(body.len)), std.c.write(fd, body.ptr, body.len));
    }
    defer {
        _ = std.c.unlink(fp_path);
        _ = std.c.rmdir(tmp_dir);
    }

    const before = mongrelkv.request.baseFingerprintDiskReadCount();
    const fp1 = (try mongrelkv.request.getCachedBaseFingerprint(a, tmp_dir)) orelse return error.TestUnexpectedResult;
    try testing.expect(fp1.is_oscar_rv_folded.?);
    try testing.expectEqual(before + 1, mongrelkv.request.baseFingerprintDiskReadCount());

    // Second lookup hits cache with zero extra disk reads.
    const fp2 = (try mongrelkv.request.getCachedBaseFingerprint(a, tmp_dir)) orelse return error.TestUnexpectedResult;
    try testing.expectEqualSlices(u8, &fp1.vo_basis_sha256.?, &fp2.vo_basis_sha256.?);
    try testing.expectEqual(before + 1, mongrelkv.request.baseFingerprintDiskReadCount());

    // Explicit invalidation forces a fresh disk read.
    mongrelkv.invalidateBaseFingerprintCache(tmp_dir);
    _ = (try mongrelkv.request.getCachedBaseFingerprint(a, tmp_dir)) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(before + 2, mongrelkv.request.baseFingerprintDiskReadCount());
}

test "mongrelkv v1.2.0: FWHT layer_quant_id 4/5 bit-exact staging (with & without RoPE) and scope_id=9 MLA fail-closed" {
    const a = testing.allocator;
    const geo = boltE4bGeometry();
    const layer_ids = [_]u16{ 5, 11, 17, 23 };
    const n_tokens: u32 = 4;
    const n_kv_heads: u16 = 2;
    const head_dim: u16 = 512;
    const elems: usize = @as(usize, n_tokens) * @as(usize, n_kv_heads) * @as(usize, head_dim);

    var k_src: [4][]f32 = undefined;
    var v_src: [4][]f32 = undefined;
    for (0..4) |li| {
        k_src[li] = try a.alloc(f32, elems);
        v_src[li] = try a.alloc(f32, elems);
        for (0..elems) |i| {
            const iv: i32 = @intCast((i + li * 7) % 19);
            k_src[li][i] = @as(f32, @floatFromInt(iv - 9)) * 0.25;
            v_src[li][i] = @as(f32, @floatFromInt(((i * 3 + li) % 23))) * 0.125 - 1.25;
        }
    }
    defer for (0..4) |li| {
        a.free(k_src[li]);
        a.free(v_src[li]);
    };

    const ref_k_thd = try a.alloc(f32, elems);
    defer a.free(ref_k_thd);
    const ref_v_thd = try a.alloc(f32, elems);
    defer a.free(ref_v_thd);
    const ref_k_bhtd = try a.alloc(f32, elems);
    defer a.free(ref_k_bhtd);
    const ref_v_bhtd = try a.alloc(f32, elems);
    defer a.free(ref_v_bhtd);
    const ref_k_bf16 = try a.alloc(u16, elems);
    defer a.free(ref_k_bf16);
    const ref_v_bf16 = try a.alloc(u16, elems);
    defer a.free(ref_v_bf16);

    const fwht_cases = [_]struct { quants: [4]mk.mk_mkkv_quant_t, pos_offset: u32 }{
        .{
            .quants = .{
                mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT,
                mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT,
                mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT,
                mk.MK_MKKV_QUANT_INT8_G32,
            },
            .pos_offset = 0,
        },
        .{
            .quants = .{
                mk.MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT,
                mk.MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT,
                mk.MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT,
                mk.MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT,
            },
            .pos_offset = 64,
        },
    };
    for (fwht_cases) |tc| {
        var layers_in: [4]mk.mk_mkkv_layer_input_t = undefined;
        for (0..4) |li| {
            layers_in[li] = .{
                .layer_id = layer_ids[li],
                .is_global = 1,
                .head_dim = head_dim,
                .quant = tc.quants[li],
                .k_f32 = k_src[li].ptr,
                .v_f32 = v_src[li].ptr,
            };
        }
        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        try testing.expectEqual(
            @as(c_int, mk.MK_OK),
            mk.mk_mkkv_encode_v2(mk.MK_SCOPE_FA_5_11_17_23, n_tokens, n_kv_heads, &layers_in, layers_in.len, 1, &raw_ptr, &raw_len),
        );
        defer mk.mk_free(raw_ptr);
        const blob = raw_ptr.?[0..raw_len];

        var vp: security.VerifiedPage = .{
            .bytes = blob,
            .crc32 = security.computeCrc32(blob),
            .sha256_hex = security.computeSha256Hex(blob),
        };
        var staged = try page_mod.stageVerifiedPage(a, &vp, &geo, .{
            .pos_offset = tc.pos_offset,
            .strict_bolt_geometry = true,
        });
        defer staged.deinit();

        var c_page: mk.mk_mkkv_page_t = undefined;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_parse(blob.ptr, blob.len, 1, &c_page));
        defer mk.mk_mkkv_page_free(&c_page);
        for (0..4) |li| {
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_dequantize_layer(&c_page, li, ref_k_thd.ptr, ref_v_thd.ptr, elems));
            if (tc.pos_offset != 0) {
                const lspec = geo.layerSpec(layer_ids[li]);
                try page_mod.rebaseRopeKeysF32(
                    ref_k_thd,
                    @as(usize, n_tokens) * @as(usize, n_kv_heads),
                    tc.pos_offset,
                    lspec.rope_style,
                    head_dim,
                    lspec.rope_dim,
                    lspec.rope_base,
                    lspec.freq_scale,
                    lspec.has_k_norm_after_rope,
                    lspec.yarn_ext_factor,
                );
            }
            try page_mod.transposeThdToBhtdChecked(ref_k_thd, ref_k_bhtd, n_tokens, n_kv_heads, head_dim);
            try page_mod.transposeThdToBhtdChecked(ref_v_thd, ref_v_bhtd, n_tokens, n_kv_heads, head_dim);
            try page_mod.f32SliceToBf16Checked(ref_k_bhtd, ref_k_bf16);
            try page_mod.f32SliceToBf16Checked(ref_v_bhtd, ref_v_bf16);
            try testing.expectEqualSlices(u16, ref_k_bf16, staged.kv_layers[li].k_bhtd_bf16);
            try testing.expectEqualSlices(u16, ref_v_bf16, staged.kv_layers[li].v_bhtd_bf16);
        }
    }

    // scope_id=9 generic_mla (layer_quant_id 6 & 7): K-only parse/dequant succeeds, strict Bolt & stageMkkv fail closed.
    const mla_specs = [_]struct { quant: mk.mk_mkkv_quant_t, hd: u16 }{
        .{ .quant = mk.MK_MKKV_QUANT_MLA_INT4_G32_FWHT, .hd = 512 },
        .{ .quant = mk.MK_MKKV_QUANT_MLA_INT4_G32_FWHT_B512, .hd = 576 },
    };
    for (mla_specs) |sp| {
        const m_elems: usize = 2 * @as(usize, sp.hd);
        const mk_src = try a.alloc(f32, m_elems);
        defer a.free(mk_src);
        for (0..m_elems) |i| {
            mk_src[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.25;
        }
        var layers_in = [_]mk.mk_mkkv_layer_input_t{.{
            .layer_id = 0,
            .is_global = 1,
            .head_dim = sp.hd,
            .quant = sp.quant,
            .k_f32 = mk_src.ptr,
            .v_f32 = null,
        }};
        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        try testing.expectEqual(
            @as(c_int, mk.MK_OK),
            mk.mk_mkkv_encode_v2(mk.MK_SCOPE_GENERIC_MLA, 2, 1, &layers_in, layers_in.len, 0, &raw_ptr, &raw_len),
        );
        defer mk.mk_free(raw_ptr);
        const blob = raw_ptr.?[0..raw_len];

        var strict_page: mk.mk_mkkv_page_t = undefined;
        try testing.expect(mk.mk_mkkv_parse(blob.ptr, blob.len, 1, &strict_page) != mk.MK_OK);

        var mla_page: mk.mk_mkkv_page_t = undefined;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_parse(blob.ptr, blob.len, 0, &mla_page));
        defer mk.mk_mkkv_page_free(&mla_page);
        try testing.expectEqual(@as(mk.mk_mkkv_scope_t, mk.MK_SCOPE_GENERIC_MLA), mla_page.scope);
        const k_out = try a.alloc(f32, m_elems);
        defer a.free(k_out);
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_dequantize_layer(&mla_page, 0, k_out.ptr, null, m_elems));

        var vp: security.VerifiedPage = .{
            .bytes = blob,
            .crc32 = security.computeCrc32(blob),
            .sha256_hex = security.computeSha256Hex(blob),
        };
        try testing.expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &vp, &geo, .{ .strict_bolt_geometry = false }));
    }

    // Verify StageOptions.max_decoded_bytes admission ceiling fails closed before allocating KV buffers.
    var cap_layers: [4]mk.mk_mkkv_layer_input_t = undefined;
    for (0..4) |li| {
        cap_layers[li] = .{
            .layer_id = layer_ids[li],
            .is_global = 1,
            .head_dim = head_dim,
            .quant = mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT,
            .k_f32 = k_src[li].ptr,
            .v_f32 = v_src[li].ptr,
        };
    }
    var cap_ptr: ?[*]u8 = null;
    var cap_len: usize = 0;
    try testing.expectEqual(
        @as(c_int, mk.MK_OK),
        mk.mk_mkkv_encode_v2(mk.MK_SCOPE_FA_5_11_17_23, n_tokens, n_kv_heads, &cap_layers, cap_layers.len, 1, &cap_ptr, &cap_len),
    );
    defer mk.mk_free(cap_ptr);
    const cap_blob = cap_ptr.?[0..cap_len];
    var cap_vp: security.VerifiedPage = .{
        .bytes = cap_blob,
        .crc32 = security.computeCrc32(cap_blob),
        .sha256_hex = security.computeSha256Hex(cap_blob),
    };
    try testing.expectError(error.DecodeFailed, page_mod.stageVerifiedPage(a, &cap_vp, &geo, .{
        .strict_bolt_geometry = true,
        .max_decoded_bytes = 1024,
    }));
}
