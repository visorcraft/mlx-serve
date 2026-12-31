//! Fail-closed MongrelKV security, manifest provenance, confined POSIX loading,
//! and multi-tenant prefix-cache isolation per `spec/SECURITY.md`.
//! Consumes the canonical C11 `mongrelkv.h` library directly (zero duplicated codec/crypto).

const std = @import("std");
const mk = @import("mongrelkv_c");

pub const MAX_PAGE_BYTES: usize = @intCast(mk.MK_MAX_PAGE_BYTES);
pub const MAX_MANIFEST_BYTES: usize = 4 * 1024 * 1024;
pub const BASE_FINGERPRINT_FILENAME = "mindfall_base_fingerprint.json";
pub const BASE_FINGERPRINT_SCHEMA_V1 = "mindfall.base_vo_fingerprint.v1";
pub const BASE_FINGERPRINT_SCHEMA_V2 = "mindfall.base_vo_fingerprint.v2";
pub const MONGRELKV_SALT_PREFIX = "mongrelkv:";
pub const STANDARD_SALT_ESCAPE_PREFIX = "standard:";

pub const SecurityError = error{
    DiskLoadingDisabled,
    InlineLoadingDisabled,
    InvalidPath,
    PathEscapesAllowlist,
    FileReadFailed,
    SizeLimitExceeded,
    InvalidManifestJson,
    InvalidHmacKey,
    ManifestHmacMismatch,
    UnsignedClientManifest,
    EnableThinkingForbidden,
    InvalidBaseFingerprint,
    MissingRawSidecar,
    ContentHashMismatch,
    CombinedChecksumMismatch,
    Crc32Mismatch,
    PageSha256Mismatch,
    MissingManifestProvenance,
    SystemPromptSha256Mismatch,
    BaseFingerprintMismatch,
    OscarFoldedMismatch,
    HybridFingerprintMismatch,
    ExpiredOrNotYetValid,
    InvalidHexDigest,
    InvalidBase64,
    OutOfMemory,
};

/// Cached result of probing `<model_dir>/mindfall_base_fingerprint.json` once per loaded model.
pub const ModelBaseFingerprint = struct {
    vo_basis_sha256: ?[64]u8 = null,
    is_oscar_rv_folded: ?bool = null,
};

pub const BaseFingerprint = struct {
    schema: ?[]const u8 = null,
    base_model_name_or_path: ?[]const u8 = null,
    vo_basis_sha256: ?[]const u8 = null,
    is_oscar_rv_folded: ?bool = null,
    rotation_kind: ?[]const u8 = null,
    rotation_sha256: ?[]const u8 = null,
};

pub const ManifestInfo = struct {
    content_hash: ?[]const u8 = null,
    checksum: ?[]const u8 = null,
    payload_reference: ?[]const u8 = null,
    manifest_hmac_hex: ?[]const u8 = null,
    system_prompt_sha256: ?[]const u8 = null,
    model_fingerprint: ?[]const u8 = null,
    tokenizer_fingerprint: ?[]const u8 = null,
    adapter_fingerprint: ?[]const u8 = null,
    prefix_token_sha256: ?[]const u8 = null,
    family: ?[]const u8 = null,
    representation_kind: ?[]const u8 = null,
    n_pos: ?u32 = null,
    tmax: ?u32 = null,
    captured_token_origin: u32 = 0,
    valid_from_ts: i64 = 0,
    valid_to_ts: i64 = 0,
    enable_thinking: ?bool = null,
    base_fingerprint: ?BaseFingerprint = null,
};

/// Server- and request-level fail-closed security expectations.
pub const Policy = struct {
    allowed_dirs: []const []const u8 = &.{},
    allow_inline_pages: bool = false,
    max_inline_bytes: usize = MAX_PAGE_BYTES,
    max_page_bytes: usize = MAX_PAGE_BYTES,
    max_manifest_bytes: usize = MAX_MANIFEST_BYTES,
    hmac_key: ?[]const u8 = null,
    require_manifest: bool = false,
    expected_crc32: ?u32 = null,
    expected_sha256_hex: ?[]const u8 = null,
    expected_system_prompt_sha256: ?[]const u8 = null,
    require_system_prompt_sha256: bool = false,
    expected_base_fingerprint: ?[]const u8 = null,
    require_base_fingerprint: bool = false,
    expected_is_oscar_rv_folded: ?bool = null,
    expected_model_fingerprint: ?[]const u8 = null,
    expected_tokenizer_fingerprint: ?[]const u8 = null,
    expected_adapter_fingerprint: ?[]const u8 = null,
    expected_prefix_token_sha256: ?[]const u8 = null,
    /// Optional explicit wall-clock Unix epoch seconds for `[valid_from_ts, valid_to_ts]` checks.
    /// When null, wall-clock `std.c.time(null)` is enforced whenever a manifest declares a validity window.
    current_unix_ts: ?i64 = null,
};

/// Verified page bytes + provenance metadata extracted strictly from verified manifest/wire.
pub const VerifiedPage = struct {
    bytes: []u8,
    crc32: u32,
    sha256_hex: [64]u8,
    captured_token_origin: u32 = 0,
    has_manifest: bool = false,
    valid_from_ts: i64 = 0,
    valid_to_ts: i64 = 0,
    system_prompt_sha256: ?[64]u8 = null,
    vo_basis_sha256: ?[64]u8 = null,
    is_oscar_rv_folded: ?bool = null,

    pub fn deinit(self: *VerifiedPage, allocator: std.mem.Allocator) void {
        allocator.free(self.bytes);
        self.* = undefined;
    }
};

/// Current wall-clock Unix timestamp in seconds (fail-closed if unavailable or negative).
pub fn currentUnixTsSeconds() SecurityError!i64 {
    if (comptime @import("builtin").os.tag == .windows) {
        const w = struct {
            extern "c" fn _time64(timer: ?*i64) i64;
        };
        const raw = w._time64(null);
        if (raw < 0) return error.ExpiredOrNotYetValid;
        return raw;
    }
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.REALTIME, &ts) != 0 or ts.sec < 0) return error.ExpiredOrNotYetValid;
    return @intCast(ts.sec);
}

/// Enforce `[valid_from_ts, valid_to_ts]` temporal bounds against `current_unix_ts` (or wall clock).
pub fn enforceValidityWindow(valid_from_ts: i64, valid_to_ts: i64, explicit_now_ts: ?i64) SecurityError!void {
    if (valid_to_ts > 0 and valid_from_ts > valid_to_ts) return error.ExpiredOrNotYetValid;
    if (explicit_now_ts == null and valid_from_ts == 0 and valid_to_ts == 0) return;
    const now_ts = explicit_now_ts orelse try currentUnixTsSeconds();
    if (now_ts < valid_from_ts) return error.ExpiredOrNotYetValid;
    if (valid_to_ts > 0 and now_ts > valid_to_ts) return error.ExpiredOrNotYetValid;
}

pub fn computeCrc32(data: []const u8) u32 {
    return mk.mk_crc32(if (data.len == 0) null else data.ptr, data.len);
}

pub fn computeSha256Hex(data: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    mk.mk_sha256(if (data.len == 0) null else data.ptr, data.len, &digest);
    var hex_buf: [65]u8 = undefined;
    mk.mk_hex_encode(&digest, 32, &hex_buf);
    var out: [64]u8 = undefined;
    @memcpy(&out, hex_buf[0..64]);
    return out;
}

pub fn computeCombinedChecksumHex(raw: []const u8, page: ?[]const u8) SecurityError![64]u8 {
    var digest: [32]u8 = undefined;
    const st = mk.mk_combined_page_checksum(
        if (raw.len == 0) null else raw.ptr,
        raw.len,
        if (page) |p| (if (p.len == 0) null else p.ptr) else null,
        if (page) |p| p.len else 0,
        &digest,
    );
    if (st != mk.MK_OK) return error.CombinedChecksumMismatch;
    var hex_buf: [65]u8 = undefined;
    mk.mk_hex_encode(&digest, 32, &hex_buf);
    var out: [64]u8 = undefined;
    @memcpy(&out, hex_buf[0..64]);
    return out;
}

/// Constant-time comparison of two 64-hex SHA-256 strings via `mk_ct_eq_hex32`.
pub fn ctEqHex32(a: []const u8, b: []const u8) SecurityError!bool {
    const a_trim = std.mem.trim(u8, a, " \t\r\n");
    const b_trim = std.mem.trim(u8, b, " \t\r\n");
    if (a_trim.len != 64 or b_trim.len != 64) return error.InvalidHexDigest;
    var az: [65]u8 = undefined;
    var bz: [65]u8 = undefined;
    @memcpy(az[0..64], a_trim);
    az[64] = 0;
    @memcpy(bz[0..64], b_trim);
    bz[64] = 0;
    var da: [32]u8 = undefined;
    var db: [32]u8 = undefined;
    if (mk.mk_hex_decode_32(&az, &da) != mk.MK_OK or mk.mk_hex_decode_32(&bz, &db) != mk.MK_OK) {
        return error.InvalidHexDigest;
    }
    return mk.mk_ct_eq_hex32(&az, &bz) != 0;
}

pub fn normalizeHex64(input: []const u8) SecurityError![64]u8 {
    const trimmed = std.mem.trim(u8, input, " \t\r\n");
    if (trimmed.len != 64) return error.InvalidHexDigest;
    var buf: [65]u8 = undefined;
    @memcpy(buf[0..64], trimmed);
    buf[64] = 0;
    var digest: [32]u8 = undefined;
    if (mk.mk_hex_decode_32(&buf, &digest) != mk.MK_OK) return error.InvalidHexDigest;
    var out_hex: [65]u8 = undefined;
    mk.mk_hex_encode(&digest, 32, &out_hex);
    var out: [64]u8 = undefined;
    @memcpy(&out, out_hex[0..64]);
    return out;
}

/// Rejects empty strings, embedded NUL bytes, tilde prefix, and `..` traversal components.
pub fn validatePathSyntax(path: []const u8) SecurityError!void {
    if (path.len == 0) return error.InvalidPath;
    if (path[0] == '~') return error.InvalidPath;
    for (path) |ch| {
        if (ch == 0) return error.InvalidPath;
    }
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |comp| {
        if (std.mem.eql(u8, comp, "..")) return error.PathEscapesAllowlist;
    }
}

pub const ConfinedRead = struct {
    bytes: []u8,
    matched_dir: []const u8,
};

/// Confined POSIX regular-file read via `mk_read_file_confined` (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`,
/// component-wise `openat(..., O_NOFOLLOW)`, `fstat(S_ISREG)`, and strict `max_bytes` cap).
pub fn readFileConfined(
    allocator: std.mem.Allocator,
    allowed_dirs: []const []const u8,
    req_path: []const u8,
    max_bytes: usize,
) SecurityError!ConfinedRead {
    if (allowed_dirs.len == 0) return error.DiskLoadingDisabled;
    try validatePathSyntax(req_path);
    if (max_bytes == 0 or max_bytes > MAX_PAGE_BYTES) return error.SizeLimitExceeded;

    const req_z = allocator.dupeSentinel(u8, req_path, 0) catch return error.OutOfMemory;
    defer allocator.free(req_z);

    var saw_security = false;
    var saw_size_limit = false;
    for (allowed_dirs) |dir| {
        if (dir.len == 0) continue;
        if (std.mem.indexOfScalar(u8, dir, 0) != null) continue;
        const dir_z = allocator.dupeSentinel(u8, dir, 0) catch return error.OutOfMemory;
        defer allocator.free(dir_z);

        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        const st = mk.mk_read_file_confined(dir_z.ptr, req_z.ptr, max_bytes, &raw_ptr, &raw_len);
        if (st == mk.MK_OK) {
            defer mk.mk_free(raw_ptr);
            const copy = allocator.alloc(u8, raw_len) catch return error.OutOfMemory;
            if (raw_len > 0) @memcpy(copy, raw_ptr.?[0..raw_len]);
            return .{ .bytes = copy, .matched_dir = dir };
        }
        if (st == mk.MK_ERR_SIZE_LIMIT) saw_size_limit = true;
        if (st == mk.MK_ERR_SECURITY) saw_security = true;
    }
    if (saw_size_limit) return error.SizeLimitExceeded;
    if (saw_security) return error.PathEscapesAllowlist;
    return error.FileReadFailed;
}

/// Optional read of a confined sibling file (returns null only when absent, fails closed on symlink/FIFO/size violation).
fn tryReadConfinedSibling(
    allocator: std.mem.Allocator,
    allowed_dir: []const u8,
    rel_path: []const u8,
    max_bytes: usize,
) SecurityError!?[]u8 {
    try validatePathSyntax(rel_path);
    const dir_z = allocator.dupeSentinel(u8, allowed_dir, 0) catch return error.OutOfMemory;
    defer allocator.free(dir_z);
    const req_z = allocator.dupeSentinel(u8, rel_path, 0) catch return error.OutOfMemory;
    defer allocator.free(req_z);

    var raw_ptr: ?[*]u8 = null;
    var raw_len: usize = 0;
    const st = mk.mk_read_file_confined(dir_z.ptr, req_z.ptr, max_bytes, &raw_ptr, &raw_len);
    if (st == mk.MK_OK) {
        defer mk.mk_free(raw_ptr);
        const copy = allocator.alloc(u8, raw_len) catch return error.OutOfMemory;
        if (raw_len > 0) @memcpy(copy, raw_ptr.?[0..raw_len]);
        return copy;
    }
    if (st == mk.MK_ERR_SIZE_LIMIT) return error.SizeLimitExceeded;
    if (st == mk.MK_ERR_SECURITY) return error.PathEscapesAllowlist;
    return null;
}

/// Strict parser for `mindfall_base_fingerprint.json` (and embedded `base_fingerprint` manifest object).
/// Closed-schema: rejects unknown keys, unknown schema versions, and non-boolean `is_oscar_rv_folded`.
pub fn parseBaseFingerprintObject(obj: std.json.ObjectMap) SecurityError!BaseFingerprint {
    var it = obj.iterator();
    while (it.next()) |entry| {
        const k = entry.key_ptr.*;
        if (!std.mem.eql(u8, k, "schema") and
            !std.mem.eql(u8, k, "base_model_name_or_path") and
            !std.mem.eql(u8, k, "vo_basis_sha256") and
            !std.mem.eql(u8, k, "is_oscar_rv_folded") and
            !std.mem.eql(u8, k, "rotation_kind") and
            !std.mem.eql(u8, k, "rotation_layers") and
            !std.mem.eql(u8, k, "rotation_sha256"))
        {
            return error.InvalidBaseFingerprint;
        }
    }
    var out: BaseFingerprint = .{};
    if (obj.get("schema")) |v| switch (v) {
        .null => {},
        .string => |s| {
            if (!std.mem.eql(u8, s, BASE_FINGERPRINT_SCHEMA_V1) and !std.mem.eql(u8, s, BASE_FINGERPRINT_SCHEMA_V2)) {
                return error.InvalidBaseFingerprint;
            }
            out.schema = s;
        },
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("base_model_name_or_path")) |v| switch (v) {
        .null => {},
        .string => |s| out.base_model_name_or_path = s,
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("vo_basis_sha256")) |v| switch (v) {
        .null => {},
        .string => |s| {
            _ = try normalizeHex64(s);
            out.vo_basis_sha256 = s;
        },
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("is_oscar_rv_folded")) |v| switch (v) {
        .null => {},
        .bool => |b| out.is_oscar_rv_folded = b,
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("rotation_kind")) |v| switch (v) {
        .null => {},
        .string => |s| out.rotation_kind = s,
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("rotation_sha256")) |v| switch (v) {
        .null => {},
        .string => |s| {
            _ = try normalizeHex64(s);
            out.rotation_sha256 = s;
        },
        else => return error.InvalidBaseFingerprint,
    };
    return out;
}

/// Parse a standalone `mindfall_base_fingerprint.json` file from a directory using confined POSIX I/O
/// and canonical `mk_base_fingerprint_parse` closed-schema validation.
pub fn readBaseFingerprintFromDir(allocator: std.mem.Allocator, dir: []const u8) SecurityError!?ModelBaseFingerprint {
    const raw = (try tryReadConfinedSibling(allocator, dir, BASE_FINGERPRINT_FILENAME, MAX_MANIFEST_BYTES)) orelse return null;
    defer allocator.free(raw);
    var c_fp: mk.mk_base_fingerprint_t = undefined;
    const st = mk.mk_base_fingerprint_parse(raw.ptr, raw.len, 0, &c_fp);
    if (st != mk.MK_OK) return error.InvalidBaseFingerprint;
    defer mk.mk_base_fingerprint_free(&c_fp);
    return .{
        .vo_basis_sha256 = if (c_fp.has_vo_basis_sha256 != 0 and c_fp.vo_basis_sha256.ptr != null)
            try normalizeHex64(c_fp.vo_basis_sha256.ptr[0..c_fp.vo_basis_sha256.len])
        else
            null,
        .is_oscar_rv_folded = if (c_fp.has_is_oscar_rv_folded != 0) (c_fp.is_oscar_rv_folded != 0) else null,
    };
}

/// Strictly parse manifest JSON bytes according to `spec/SECURITY.md`.
/// Enforces the canonical 42-key closed Mindfall `MemoryPageManifest` schema and rejects
/// duplicate JSON keys, unknown top-level/nested fields, and non-conforming types via `mk_manifest_parse`.
pub fn parseManifestJson(allocator: std.mem.Allocator, json_bytes: []const u8) SecurityError!struct {
    parsed: std.json.Parsed(std.json.Value),
    info: ManifestInfo,
} {
    if (json_bytes.len == 0 or json_bytes.len > MAX_MANIFEST_BYTES) return error.InvalidManifestJson;
    var c_man: mk.mk_manifest_t = undefined;
    const c_st = mk.mk_manifest_parse(json_bytes.ptr, json_bytes.len, &c_man);
    if (c_st != mk.MK_OK) return error.InvalidManifestJson;
    defer mk.mk_manifest_free(&c_man);
    if (c_man.has_enable_thinking != 0 and c_man.enable_thinking != 0) {
        return error.EnableThinkingForbidden;
    }

    const parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return error.InvalidManifestJson;
    errdefer parsed.deinit();
    if (parsed.value != .object) return error.InvalidManifestJson;
    const obj = parsed.value.object;

    var info: ManifestInfo = .{
        .valid_from_ts = c_man.valid_from_ts,
        .valid_to_ts = c_man.valid_to_ts,
    };
    if (obj.get("enable_thinking")) |v| switch (v) {
        .null => info.enable_thinking = null,
        .bool => |b| {
            if (b) return error.EnableThinkingForbidden;
            info.enable_thinking = false;
        },
        else => return error.EnableThinkingForbidden,
    };
    if (obj.get("content_hash")) |v| switch (v) {
        .null => {},
        .string => |s| info.content_hash = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("checksum")) |v| switch (v) {
        .null => {},
        .string => |s| info.checksum = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("payload_reference")) |v| switch (v) {
        .null => {},
        .string => |s| info.payload_reference = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("manifest_hmac_hex")) |v| switch (v) {
        .null => {},
        .string => |s| info.manifest_hmac_hex = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("system_prompt_sha256")) |v| switch (v) {
        .null => {},
        .string => |s| {
            _ = try normalizeHex64(s);
            info.system_prompt_sha256 = s;
        },
        else => return error.InvalidManifestJson,
    };
    if (obj.get("model_fingerprint")) |v| switch (v) {
        .null => {},
        .string => |s| info.model_fingerprint = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("tokenizer_fingerprint")) |v| switch (v) {
        .null => {},
        .string => |s| info.tokenizer_fingerprint = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("adapter_fingerprint")) |v| switch (v) {
        .null => {},
        .string => |s| info.adapter_fingerprint = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("prefix_token_sha256")) |v| switch (v) {
        .null => {},
        .string => |s| info.prefix_token_sha256 = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("family")) |v| switch (v) {
        .null => {},
        .string => |s| info.family = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("representation_kind")) |v| switch (v) {
        .null => {},
        .string => |s| info.representation_kind = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("n_pos")) |v| switch (v) {
        .null => {},
        .integer => |i| {
            if (i < 0 or i > std.math.maxInt(u32)) return error.InvalidManifestJson;
            info.n_pos = @intCast(i);
        },
        else => return error.InvalidManifestJson,
    };
    if (obj.get("tmax")) |v| switch (v) {
        .null => {},
        .integer => |i| {
            if (i < 0 or i > std.math.maxInt(u32)) return error.InvalidManifestJson;
            info.tmax = @intCast(i);
        },
        else => return error.InvalidManifestJson,
    };
    if (obj.get("captured_token_origin")) |v| switch (v) {
        .null => {},
        .integer => |i| {
            if (i < 0 or i > std.math.maxInt(u32)) return error.InvalidManifestJson;
            info.captured_token_origin = @intCast(i);
        },
        else => return error.InvalidManifestJson,
    };
    if (obj.get("base_fingerprint")) |v| switch (v) {
        .null => {},
        .object => |bobj| info.base_fingerprint = try parseBaseFingerprintObject(bobj),
        else => return error.InvalidBaseFingerprint,
    };
    return .{ .parsed = parsed, .info = info };
}

/// Verify canonical RFC 2104 HMAC-SHA256 over manifest JSON via `mk_verify_manifest_json_hmac`.
pub fn verifyManifestHmac(manifest_json: []const u8, hmac_key: []const u8) SecurityError!void {
    if (hmac_key.len == 0) return error.InvalidHmacKey;
    const st = mk.mk_verify_manifest_json_hmac(
        manifest_json.ptr,
        manifest_json.len,
        hmac_key.ptr,
        hmac_key.len,
    );
    if (st != mk.MK_OK) return error.ManifestHmacMismatch;
}

/// Verify a page's wire integrity, optional/mandatory manifest, HMAC, `.raw` combined checksum,
/// `system_prompt_sha256`, and `base_fingerprint` (`vo_basis_sha256` + `is_oscar_rv_folded`).
pub fn verifyPageAndManifest(
    allocator: std.mem.Allocator,
    page_bytes: []u8,
    manifest_json: ?[]const u8,
    raw_bytes: ?[]const u8,
    policy: Policy,
) SecurityError!VerifiedPage {
    if (page_bytes.len == 0 or page_bytes.len > policy.max_page_bytes or page_bytes.len > MAX_PAGE_BYTES) {
        return error.SizeLimitExceeded;
    }

    const crc = computeCrc32(page_bytes);
    if (policy.expected_crc32) |exp_crc| {
        if (crc != exp_crc) return error.Crc32Mismatch;
    }
    const sha_hex = computeSha256Hex(page_bytes);
    if (policy.expected_sha256_hex) |exp_sha| {
        if (!try ctEqHex32(&sha_hex, exp_sha)) return error.PageSha256Mismatch;
    }

    const needs_sys_prov = policy.require_system_prompt_sha256 or policy.expected_system_prompt_sha256 != null;
    const needs_base_prov = policy.require_base_fingerprint or policy.expected_base_fingerprint != null or policy.expected_is_oscar_rv_folded != null;
    const needs_hybrid_fp = policy.expected_model_fingerprint != null or policy.expected_tokenizer_fingerprint != null or
        policy.expected_adapter_fingerprint != null or policy.expected_prefix_token_sha256 != null;

    // Optional binary hybrid envelope verification & envelope<->manifest cross-check (`spec/SECURITY.md` §2).
    const page_fmt = mk.mk_detect_format(page_bytes.ptr, page_bytes.len);
    const is_hybrid_page = (page_fmt == mk.MK_FORMAT_MHSP or page_fmt == mk.MK_FORMAT_CHSP);
    var hyb_env: mk.mk_hybrid_envelope_t = undefined;
    var have_hyb_env = false;
    if (is_hybrid_page and (manifest_json != null or needs_hybrid_fp)) {
        if (mk.mk_hybrid_envelope_decode(page_bytes.ptr, page_bytes.len, &hyb_env) != mk.MK_OK) {
            return error.HybridFingerprintMismatch;
        }
        have_hyb_env = true;
        if (policy.expected_model_fingerprint) |exp| {
            const env_hex = encodeDigestHex32(&hyb_env.model_fingerprint);
            if (!try ctEqHex32(&env_hex, exp)) return error.HybridFingerprintMismatch;
        }
        if (policy.expected_tokenizer_fingerprint) |exp| {
            const env_hex = encodeDigestHex32(&hyb_env.tokenizer_fingerprint);
            if (!try ctEqHex32(&env_hex, exp)) return error.HybridFingerprintMismatch;
        }
        if (policy.expected_adapter_fingerprint) |exp| {
            const env_hex = encodeDigestHex32(&hyb_env.adapter_fingerprint);
            if (!try ctEqHex32(&env_hex, exp)) return error.HybridFingerprintMismatch;
        }
        if (policy.expected_prefix_token_sha256) |exp| {
            const env_hex = encodeDigestHex32(&hyb_env.prefix_token_sha256);
            if (!try ctEqHex32(&env_hex, exp)) return error.HybridFingerprintMismatch;
        }
    }

    var out: VerifiedPage = .{
        .bytes = page_bytes,
        .crc32 = crc,
        .sha256_hex = sha_hex,
    };

    const mjson = manifest_json orelse {
        const need_man_only = policy.require_manifest or policy.hmac_key != null or needs_sys_prov or needs_base_prov or (!have_hyb_env and needs_hybrid_fp);
        if (need_man_only) return error.MissingManifestProvenance;
        return out;
    };

    if (mjson.len > policy.max_manifest_bytes or mjson.len > MAX_MANIFEST_BYTES) {
        return error.SizeLimitExceeded;
    }

    if (policy.hmac_key) |key| {
        try verifyManifestHmac(mjson, key);
    }

    var mp = try parseManifestJson(allocator, mjson);
    defer mp.parsed.deinit();
    const info = mp.info;
    out.has_manifest = true;
    out.captured_token_origin = info.captured_token_origin;
    out.valid_from_ts = info.valid_from_ts;
    out.valid_to_ts = info.valid_to_ts;

    // Temporal validity window `[valid_from_ts, valid_to_ts]` (`spec/SECURITY.md` §1.2).
    try enforceValidityWindow(info.valid_from_ts, info.valid_to_ts, policy.current_unix_ts);

    // Cross-check manifest fields against binary format & hybrid envelope (`spec/SECURITY.md` §2).
    if (page_fmt == mk.MK_FORMAT_MKKV) {
        if (info.representation_kind) |rk| {
            if (rk.len > 0 and !std.mem.eql(u8, rk, "mongrel_kv")) {
                return error.InvalidManifestJson;
            }
        }
    } else if (have_hyb_env) {
        if (info.captured_token_origin != 0) return error.InvalidManifestJson;
        const exp_family = if (page_fmt == mk.MK_FORMAT_MHSP) "qwen4" else "cascade";
        const exp_rep = if (page_fmt == mk.MK_FORMAT_MHSP) "qwen4_hybrid_state" else "cascade_hybrid_state";
        if (info.family) |fam| {
            if (!std.mem.eql(u8, fam, exp_family)) return error.HybridFingerprintMismatch;
        }
        if (info.representation_kind) |rk| {
            if (rk.len > 0 and !std.mem.eql(u8, rk, exp_rep)) return error.HybridFingerprintMismatch;
        }
        if (info.n_pos) |m_npos| {
            if (m_npos != hyb_env.n_pos) return error.HybridFingerprintMismatch;
        }
        if (info.tmax) |m_tmax| {
            if (m_tmax != hyb_env.tmax) return error.HybridFingerprintMismatch;
        }
        if (info.model_fingerprint) |mf| {
            if (mf.len > 0) {
                const env_hex = encodeDigestHex32(&hyb_env.model_fingerprint);
                if (!try ctEqHex32(&env_hex, mf)) return error.HybridFingerprintMismatch;
            }
        }
        if (info.tokenizer_fingerprint) |tf| {
            if (tf.len > 0) {
                const env_hex = encodeDigestHex32(&hyb_env.tokenizer_fingerprint);
                if (!try ctEqHex32(&env_hex, tf)) return error.HybridFingerprintMismatch;
            }
        }
        if (info.adapter_fingerprint) |af| {
            if (af.len > 0) {
                const env_hex = encodeDigestHex32(&hyb_env.adapter_fingerprint);
                if (!try ctEqHex32(&env_hex, af)) return error.HybridFingerprintMismatch;
            }
        }
        if (info.prefix_token_sha256) |pt| {
            const env_hex = encodeDigestHex32(&hyb_env.prefix_token_sha256);
            if (!try ctEqHex32(&env_hex, pt)) return error.HybridFingerprintMismatch;
        }
    }

    // Combined `.raw` + latent checksum enforcement (`spec/SECURITY.md` §1.1).
    // When HMAC authentication is enabled, `.raw` sidecar binding (`content_hash` + `checksum`) is mandatory
    // so an attacker cannot swap a different page behind a validly-signed manifest.
    const has_content_hash = info.content_hash != null and info.content_hash.?.len > 0;
    const has_checksum = info.checksum != null and info.checksum.?.len > 0;
    const require_binding = policy.hmac_key != null;
    if (require_binding and (!has_content_hash or !has_checksum)) {
        return error.CombinedChecksumMismatch;
    }
    if (has_content_hash or has_checksum or require_binding) {
        const raw = raw_bytes orelse return error.MissingRawSidecar;
        if (has_content_hash) {
            const actual_raw_sha = computeSha256Hex(raw);
            if (!try ctEqHex32(&actual_raw_sha, info.content_hash.?)) return error.ContentHashMismatch;
        }
        if (has_checksum) {
            const combined = try computeCombinedChecksumHex(raw, page_bytes);
            if (!try ctEqHex32(&combined, info.checksum.?)) return error.CombinedChecksumMismatch;
        }
    }

    // `system_prompt_sha256` provenance (`spec/SECURITY.md` §2.1).
    if (info.system_prompt_sha256) |sys_sha| {
        out.system_prompt_sha256 = try normalizeHex64(sys_sha);
    }
    if (needs_sys_prov) {
        const obs = out.system_prompt_sha256 orelse return error.MissingManifestProvenance;
        if (policy.expected_system_prompt_sha256) |exp| {
            if (!try ctEqHex32(&obs, exp)) return error.SystemPromptSha256Mismatch;
        }
    }

    // `base_fingerprint` / `vo_basis_sha256` & `is_oscar_rv_folded` (`spec/SECURITY.md` §2.2).
    if (info.base_fingerprint) |bf| {
        if (bf.vo_basis_sha256) |vo| out.vo_basis_sha256 = try normalizeHex64(vo);
        out.is_oscar_rv_folded = bf.is_oscar_rv_folded;
    }
    if (needs_base_prov) {
        if (policy.expected_base_fingerprint != null or policy.require_base_fingerprint) {
            const obs_vo = out.vo_basis_sha256 orelse return error.MissingManifestProvenance;
            if (policy.expected_base_fingerprint) |exp_vo| {
                if (!try ctEqHex32(&obs_vo, exp_vo)) return error.BaseFingerprintMismatch;
            }
        }
        if (policy.expected_is_oscar_rv_folded) |exp_folded| {
            const obs_folded = out.is_oscar_rv_folded orelse return error.MissingManifestProvenance;
            if (obs_folded != exp_folded) return error.OscarFoldedMismatch;
        }
    }

    // Optional manifest-level model/tokenizer/adapter/prefix fingerprints.
    if (policy.expected_model_fingerprint) |exp| {
        const obs = info.model_fingerprint orelse return error.MissingManifestProvenance;
        if (obs.len == 0 or !ctEqBytes(obs, exp)) return error.HybridFingerprintMismatch;
    }
    if (policy.expected_tokenizer_fingerprint) |exp| {
        const obs = info.tokenizer_fingerprint orelse return error.MissingManifestProvenance;
        if (obs.len == 0 or !ctEqBytes(obs, exp)) return error.HybridFingerprintMismatch;
    }
    if (policy.expected_adapter_fingerprint) |exp| {
        const obs = info.adapter_fingerprint orelse return error.MissingManifestProvenance;
        if (obs.len == 0 or !ctEqBytes(obs, exp)) return error.HybridFingerprintMismatch;
    }
    if (policy.expected_prefix_token_sha256) |exp| {
        const obs = info.prefix_token_sha256 orelse return error.MissingManifestProvenance;
        if (!try ctEqHex32(obs, exp)) return error.HybridFingerprintMismatch;
    }

    return out;
}

fn encodeDigestHex32(digest: *const [32]u8) [64]u8 {
    var hex_buf: [65]u8 = undefined;
    mk.mk_hex_encode(digest, 32, &hex_buf);
    var out: [64]u8 = undefined;
    @memcpy(&out, hex_buf[0..64]);
    return out;
}

fn sha256UpdateTrimmedLower(ctx: *mk.mk_sha256_ctx_t, raw: []const u8) void {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    var lower_buf: [64]u8 = undefined;
    if (trimmed.len <= lower_buf.len) {
        for (trimmed, 0..) |ch, idx| lower_buf[idx] = std.ascii.toLower(ch);
        if (trimmed.len > 0) mk.mk_sha256_update(ctx, &lower_buf, trimmed.len);
    } else {
        for (trimmed) |ch| {
            const lc = [_]u8{std.ascii.toLower(ch)};
            mk.mk_sha256_update(ctx, &lc, 1);
        }
    }
}

fn ctEqBytes(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    return mk.mk_ct_eq(if (a.len == 0) null else a.ptr, if (b.len == 0) null else b.ptr, a.len) != 0;
}

/// Load a MongrelKV page from an allowlisted directory via canonical `mk_read_confined_bundle`
/// (single pinned parent `dirfd` with `O_NOFOLLOW | O_DIRECTORY`, eliminating root/directory TOCTOU
/// between the page, `.manifest.json`, and `.raw` sidecars) and verify under `policy`.
pub fn loadConfinedPage(
    allocator: std.mem.Allocator,
    req_path: []const u8,
    policy: Policy,
) SecurityError!VerifiedPage {
    if (policy.allowed_dirs.len == 0) return error.DiskLoadingDisabled;
    try validatePathSyntax(req_path);
    const max_bytes = @min(policy.max_page_bytes, MAX_PAGE_BYTES);
    if (max_bytes == 0) return error.SizeLimitExceeded;

    const req_z = allocator.dupeSentinel(u8, req_path, 0) catch return error.OutOfMemory;
    defer allocator.free(req_z);

    var saw_security = false;
    var saw_size_limit = false;
    for (policy.allowed_dirs) |dir| {
        if (dir.len == 0) continue;
        if (std.mem.indexOfScalar(u8, dir, 0) != null) continue;
        const dir_z = allocator.dupeSentinel(u8, dir, 0) catch return error.OutOfMemory;
        defer allocator.free(dir_z);

        var bundle: mk.mk_confined_bundle_t = std.mem.zeroes(mk.mk_confined_bundle_t);
        const st = mk.mk_read_confined_bundle(dir_z.ptr, req_z.ptr, max_bytes, &bundle);
        if (st == mk.MK_OK) {
            defer mk.mk_confined_bundle_free(&bundle);
            const page_copy = allocator.alloc(u8, bundle.page_len) catch return error.OutOfMemory;
            errdefer allocator.free(page_copy);
            if (bundle.page_len > 0) @memcpy(page_copy, bundle.page_bytes[0..bundle.page_len]);
            const manifest_slice: ?[]const u8 = if (bundle.has_manifest != 0 and bundle.manifest_json != null)
                bundle.manifest_json[0..bundle.manifest_len]
            else
                null;
            const raw_slice: ?[]const u8 = if (bundle.has_raw != 0)
                (if (bundle.raw_bytes != null) bundle.raw_bytes[0..bundle.raw_len] else &.{})
            else
                null;
            return verifyPageAndManifest(allocator, page_copy, manifest_slice, raw_slice, policy);
        }
        if (st == mk.MK_ERR_SIZE_LIMIT) saw_size_limit = true;
        if (st == mk.MK_ERR_SECURITY) saw_security = true;
    }
    if (saw_size_limit) return error.SizeLimitExceeded;
    if (saw_security) return error.PathEscapesAllowlist;
    return error.FileReadFailed;
}

/// Decode and verify an opt-in inline base64 page payload (`allow_inline_pages == true` required).
/// Client-supplied `manifest_json` is rejected unless `policy.hmac_key != null` so unsigned caller JSON
/// can never forge or satisfy provenance requirements (`spec/SECURITY.md` §2.1-2.2).
pub fn loadInlinePageBase64(
    allocator: std.mem.Allocator,
    b64: []const u8,
    manifest_json: ?[]const u8,
    raw_bytes: ?[]const u8,
    policy: Policy,
) SecurityError!VerifiedPage {
    if (!policy.allow_inline_pages) return error.InlineLoadingDisabled;
    if (manifest_json) |mjson| {
        if (mjson.len > policy.max_manifest_bytes or mjson.len > MAX_MANIFEST_BYTES) {
            return error.SizeLimitExceeded;
        }
        if (policy.hmac_key == null) return error.UnsignedClientManifest;
    }
    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return error.InvalidBase64;
    if (dec_len == 0 or dec_len > policy.max_inline_bytes or dec_len > policy.max_page_bytes or dec_len > MAX_PAGE_BYTES) {
        return error.SizeLimitExceeded;
    }
    const bytes = allocator.alloc(u8, dec_len) catch return error.OutOfMemory;
    errdefer allocator.free(bytes);
    std.base64.standard.Decoder.decode(bytes, b64) catch return error.InvalidBase64;
    return verifyPageAndManifest(allocator, bytes, manifest_json, raw_bytes, policy);
}

fn stripExtension(path: []const u8) []const u8 {
    const base_start = if (std.mem.lastIndexOfScalar(u8, path, '/')) |idx| idx + 1 else 0;
    if (std.mem.lastIndexOfScalar(u8, path[base_start..], '.')) |dot| {
        if (dot > 0) return path[0 .. base_start + dot];
    }
    return path;
}

/// Compute the normative multi-tenant prefix-cache isolation salt (`spec/SECURITY.md` §5):
/// `mongrelkv:<SHA256("mongrelkv:salt_v1:" || tenant_id || "\0" || le32(pos_offset) || "\0" ||
///            system_prompt_sha256 || "\0" || base_fingerprint || ("\0" || page_sha256)*)>`
pub fn computePrefixCacheIsolationSalt(
    tenant_id: []const u8,
    page_sha256s: []const []const u8,
    system_prompt_sha256: ?[]const u8,
    base_fingerprint: ?[]const u8,
    pos_offset: u32,
) [MONGRELKV_SALT_PREFIX.len + 64]u8 {
    var ctx: mk.mk_sha256_ctx_t = undefined;
    mk.mk_sha256_init(&ctx);
    const domain = "mongrelkv:salt_v1:";
    mk.mk_sha256_update(&ctx, domain.ptr, domain.len);
    if (tenant_id.len > 0) mk.mk_sha256_update(&ctx, tenant_id.ptr, tenant_id.len);
    const nul = [_]u8{0};
    mk.mk_sha256_update(&ctx, &nul, 1);
    var off_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &off_le, pos_offset, .little);
    mk.mk_sha256_update(&ctx, &off_le, 4);
    mk.mk_sha256_update(&ctx, &nul, 1);
    if (system_prompt_sha256) |s| sha256UpdateTrimmedLower(&ctx, s);
    mk.mk_sha256_update(&ctx, &nul, 1);
    if (base_fingerprint) |b| sha256UpdateTrimmedLower(&ctx, b);
    for (page_sha256s) |sha| {
        mk.mk_sha256_update(&ctx, &nul, 1);
        sha256UpdateTrimmedLower(&ctx, sha);
    }
    var digest: [32]u8 = undefined;
    mk.mk_sha256_final(&ctx, &digest);
    var hex_buf: [65]u8 = undefined;
    mk.mk_hex_encode(&digest, 32, &hex_buf);

    var out: [MONGRELKV_SALT_PREFIX.len + 64]u8 = undefined;
    @memcpy(out[0..MONGRELKV_SALT_PREFIX.len], MONGRELKV_SALT_PREFIX);
    @memcpy(out[MONGRELKV_SALT_PREFIX.len..], hex_buf[0..64]);
    return out;
}

/// Escape any standard (non-MongrelKV) caller cache salt attempting to spoof `"mongrelkv:"` (`spec/SECURITY.md` §5).
pub fn escapeStandardCacheSalt(allocator: std.mem.Allocator, salt: []const u8) ![]u8 {
    if (std.mem.startsWith(u8, salt, MONGRELKV_SALT_PREFIX)) {
        return std.fmt.allocPrint(allocator, "{s}{s}", .{ STANDARD_SALT_ESCAPE_PREFIX, salt });
    }
    return allocator.dupe(u8, salt);
}

/// Hash a standard caller cache salt / group string with `"mongrelkv:"` spoofing escape applied in place.
pub fn hashEscapedStandardCacheSalt(seed: u64, salt: []const u8) u64 {
    var h = std.hash.Wyhash.init(seed);
    if (std.mem.startsWith(u8, salt, MONGRELKV_SALT_PREFIX)) {
        h.update(STANDARD_SALT_ESCAPE_PREFIX);
    }
    h.update(salt);
    return h.final();
}

/// Non-zero 64-bit cache variant tag derived from a cryptographic `mongrelkv:<sha256>` isolation salt.
pub fn variantFromIsolationSalt(salt: []const u8) u64 {
    const h = std.hash.Wyhash.hash(0x4d4b_4b56_5341_4c54, salt);
    return if (h == 0) 1 else h;
}
