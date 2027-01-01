//! Fail-closed MongrelKV security, manifest provenance, confined POSIX loading,
//! and multi-tenant prefix-cache isolation per `spec/SECURITY.md`.
//! Consumes the canonical C11 `mongrelkv.h` library directly (zero duplicated codec/crypto).

const std = @import("std");
const builtin = @import("builtin");
const mk = @import("mongrelkv_c");
const env = @import("../../env.zig");

pub const MAX_PAGE_BYTES: usize = @intCast(mk.MK_MAX_PAGE_BYTES);
pub const MAX_DECODED_BYTES: usize = @intCast(mk.MK_MAX_DECODED_BYTES);
pub const HARD_MAX_PAGE_BYTES: usize = @intCast(mk.MK_HARD_MAX_PAGE_BYTES);
pub const HARD_MAX_DECODED_BYTES: usize = @intCast(mk.MK_HARD_MAX_DECODED_BYTES);
pub const MAX_MANIFEST_BYTES: usize = @intCast(mk.MK_MAX_MANIFEST_BYTES);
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
    InvalidByteLimitEnv,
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

pub const ByteCeilingKind = enum {
    blob,
    decoded,
};

pub const BlobCeilingSource = enum {
    page_limit,
    page_explicit_limit,
    inline_explicit_limit,
    inline_env_limit,
    inline_explicit_and_page_explicit_limits,
    inline_explicit_and_page_env_limits,
    inline_env_and_page_explicit_limits,
    inline_env_and_page_env_limits,
};

/// Exact full-page byte ceiling diagnostic populated whenever a blob or decoded FP32 cap is exceeded.
pub const ByteCeilingExceeded = struct {
    kind: ByteCeilingKind,
    required_bytes: u64,
    limit_bytes: usize,
    hard_max_bytes: usize,
    blob_source: BlobCeilingSource = .page_limit,

    pub fn formatHint(self: ByteCeilingExceeded, buf: []u8) []const u8 {
        if (self.required_bytes > self.hard_max_bytes) {
            return std.fmt.bufPrint(
                buf,
                "exceeds hard maximum {d} bytes",
                .{self.hard_max_bytes},
            ) catch buf[0..0];
        }
        return switch (self.kind) {
            .blob => switch (self.blob_source) {
                .page_limit => std.fmt.bufPrint(
                    buf,
                    "set MONGRELKV_MAX_BLOB_BYTES to at least {d} or pass max_page_bytes={d} to override",
                    .{ self.required_bytes, self.required_bytes },
                ) catch buf[0..0],
                .page_explicit_limit => std.fmt.bufPrint(
                    buf,
                    "pass max_page_bytes={d} to override",
                    .{self.required_bytes},
                ) catch buf[0..0],
                .inline_explicit_limit => std.fmt.bufPrint(
                    buf,
                    "pass max_inline_bytes={d} to override",
                    .{self.required_bytes},
                ) catch buf[0..0],
                .inline_env_limit => std.fmt.bufPrint(
                    buf,
                    "set MONGRELKV_MAX_BLOB_BYTES to at least {d} or pass max_inline_bytes={d} to override",
                    .{ self.required_bytes, self.required_bytes },
                ) catch buf[0..0],
                .inline_explicit_and_page_explicit_limits => std.fmt.bufPrint(
                    buf,
                    "pass max_inline_bytes={d} and max_page_bytes={d} to override",
                    .{ self.required_bytes, self.required_bytes },
                ) catch buf[0..0],
                .inline_explicit_and_page_env_limits => std.fmt.bufPrint(
                    buf,
                    "pass max_inline_bytes={d} and either set MONGRELKV_MAX_BLOB_BYTES to at least {d} or pass max_page_bytes={d} to override",
                    .{ self.required_bytes, self.required_bytes, self.required_bytes },
                ) catch buf[0..0],
                .inline_env_and_page_explicit_limits => std.fmt.bufPrint(
                    buf,
                    "pass max_page_bytes={d} and either set MONGRELKV_MAX_BLOB_BYTES to at least {d} or pass max_inline_bytes={d} to override",
                    .{ self.required_bytes, self.required_bytes, self.required_bytes },
                ) catch buf[0..0],
                .inline_env_and_page_env_limits => std.fmt.bufPrint(
                    buf,
                    "set MONGRELKV_MAX_BLOB_BYTES to at least {d}, or pass both max_inline_bytes={d} and max_page_bytes={d} to override",
                    .{ self.required_bytes, self.required_bytes, self.required_bytes },
                ) catch buf[0..0],
            },
            .decoded => std.fmt.bufPrint(
                buf,
                "set MONGRELKV_MAX_DECODED_BYTES to at least {d} or pass max_decoded_bytes={d} to override",
                .{ self.required_bytes, self.required_bytes },
            ) catch buf[0..0],
        };
    }

    pub fn formatMessage(self: ByteCeilingExceeded, buf: []u8) []const u8 {
        var hint_buf: [256]u8 = undefined;
        const hint = self.formatHint(&hint_buf);
        return switch (self.kind) {
            .blob => std.fmt.bufPrint(
                buf,
                "MongrelKV blob size {d} bytes exceeds limit {d} ({s})",
                .{ self.required_bytes, self.limit_bytes, hint },
            ) catch buf[0..0],
            .decoded => std.fmt.bufPrint(
                buf,
                "MongrelKV expanded FP32 size {d} bytes exceeds limit {d} ({s})",
                .{ self.required_bytes, self.limit_bytes, hint },
            ) catch buf[0..0],
        };
    }
};

fn parseByteLimitEnvStrict(raw_opt: ?[:0]const u8, default_bytes: usize, hard_max: usize) SecurityError!usize {
    const raw = raw_opt orelse return default_bytes;
    if (raw.len == 0) return error.InvalidByteLimitEnv;
    var acc: u64 = 0;
    for (raw) |ch| {
        if (ch < '0' or ch > '9') return error.InvalidByteLimitEnv;
        const d: u64 = ch - '0';
        if (acc > (@as(u64, hard_max) - d) / 10) return error.InvalidByteLimitEnv;
        acc = acc * 10 + d;
    }
    if (acc == 0 or acc > @as(u64, hard_max)) return error.InvalidByteLimitEnv;
    return @intCast(acc);
}

/// Resolve effective serialized blob ceiling (`explicit` > `MONGRELKV_MAX_BLOB_BYTES` > `MAX_PAGE_BYTES`),
/// failing closed on invalid environment values or out-of-range explicit bounds.
pub fn resolveMaxBlobBytes(explicit: ?usize) SecurityError!usize {
    const env_limit = try parseByteLimitEnvStrict(env.span(.MONGRELKV_MAX_BLOB_BYTES), MAX_PAGE_BYTES, HARD_MAX_PAGE_BYTES);
    if (explicit) |v| {
        if (v == 0 or v > HARD_MAX_PAGE_BYTES) return error.SizeLimitExceeded;
        return v;
    }
    return env_limit;
}

/// Resolve effective expanded FP32 ceiling (`explicit` > `MONGRELKV_MAX_DECODED_BYTES` > `MAX_DECODED_BYTES`),
/// failing closed on invalid environment values or out-of-range explicit bounds.
pub fn resolveMaxDecodedBytes(explicit: ?usize) SecurityError!usize {
    const env_limit = try parseByteLimitEnvStrict(env.span(.MONGRELKV_MAX_DECODED_BYTES), MAX_DECODED_BYTES, HARD_MAX_DECODED_BYTES);
    if (explicit) |v| {
        if (v == 0 or v > HARD_MAX_DECODED_BYTES) return error.SizeLimitExceeded;
        return v;
    }
    return env_limit;
}

pub const FileStatIdentity = struct {
    dev: u64 = 0,
    ino: u64 = 0,
    size: u64 = 0,
    mtime_sec: i64 = 0,
    mtime_nsec: i64 = 0,
    ctime_sec: i64 = 0,
    ctime_nsec: i64 = 0,

    pub fn eql(a: FileStatIdentity, b: FileStatIdentity) bool {
        return a.dev == b.dev and
            a.ino == b.ino and
            a.size == b.size and
            a.mtime_sec == b.mtime_sec and
            a.mtime_nsec == b.mtime_nsec and
            a.ctime_sec == b.ctime_sec and
            a.ctime_nsec == b.ctime_nsec;
    }
};

pub const BundleStatIdentity = struct {
    page: FileStatIdentity,
    has_manifest: bool = false,
    manifest: FileStatIdentity = .{},
    has_raw: bool = false,
    raw: FileStatIdentity = .{},

    pub fn eql(a: BundleStatIdentity, b: BundleStatIdentity) bool {
        if (!a.page.eql(b.page)) return false;
        if (a.has_manifest != b.has_manifest) return false;
        if (a.has_manifest and !a.manifest.eql(b.manifest)) return false;
        if (a.has_raw != b.has_raw) return false;
        if (a.has_raw and !a.raw.eql(b.raw)) return false;
        return true;
    }
};

pub const ConfinedBundleRaw = struct {
    page_bytes: []u8,
    page_crc32: u32,
    page_sha256: [64]u8,
    manifest_json: ?[]u8 = null,
    manifest_sha256: ?[64]u8 = null,
    raw_bytes: ?[]u8 = null,
    raw_sha256: ?[64]u8 = null,
    /// Present only when every file in the bundle passed pre-read == post-read `fstat(fd)`
    /// identity verification so torn mid-read writes can never poison path metadata.
    stable_bundle_id: ?BundleStatIdentity = null,

    pub fn deinit(self: *ConfinedBundleRaw, allocator: std.mem.Allocator) void {
        if (self.page_bytes.len > 0) allocator.free(self.page_bytes);
        if (self.manifest_json) |m| allocator.free(m);
        if (self.raw_bytes) |r| allocator.free(r);
        self.* = undefined;
    }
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
    max_inline_bytes: ?usize = null,
    max_page_bytes: ?usize = null,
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
    manifest_sha256: ?[64]u8 = null,
    raw_sha256: ?[64]u8 = null,
    valid_from_ts: i64 = 0,
    valid_to_ts: i64 = 0,
    system_prompt_sha256: ?[64]u8 = null,
    vo_basis_sha256: ?[64]u8 = null,
    is_oscar_rv_folded: ?bool = null,
    stable_bundle_id: ?BundleStatIdentity = null,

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

const ConfinedParent = struct {
    dir_fd: std.c.fd_t,
    leaf_buf: [256]u8,
    leaf_len: usize,

    fn leafSlice(self: *const ConfinedParent) []const u8 {
        return self.leaf_buf[0..self.leaf_len];
    }

    fn close(self: *ConfinedParent) void {
        if (self.dir_fd >= 0) {
            _ = std.c.close(self.dir_fd);
            self.dir_fd = -1;
        }
    }
};

fn statFdIdentity(
    fd: std.c.fd_t,
    max_bytes_opt: ?usize,
    is_blob_ceiling: bool,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!FileStatIdentity {
    if (comptime builtin.os.tag == .windows) return error.FileReadFailed;
    if (comptime builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const rc = std.c.statx(
            fd,
            "",
            std.os.linux.AT.EMPTY_PATH,
            .{ .TYPE = true, .MODE = true, .INO = true, .SIZE = true, .MTIME = true, .CTIME = true },
            &stx,
        );
        if (rc != 0) return error.FileReadFailed;
        if (!stx.mask.TYPE or !stx.mask.INO or !stx.mask.SIZE or !stx.mask.MTIME or !stx.mask.CTIME) {
            return error.FileReadFailed;
        }
        if ((@as(u32, stx.mode) & std.posix.S.IFMT) != std.posix.S.IFREG) return error.PathEscapesAllowlist;
        if (max_bytes_opt) |max_bytes| {
            if (stx.size > max_bytes) {
                if (is_blob_ceiling) if (ceiling_out) |ce| {
                    ce.* = .{
                        .kind = .blob,
                        .required_bytes = stx.size,
                        .limit_bytes = max_bytes,
                        .hard_max_bytes = HARD_MAX_PAGE_BYTES,
                    };
                };
                return error.SizeLimitExceeded;
            }
        }
        return .{
            .dev = (@as(u64, stx.dev_major) << 32) | @as(u64, stx.dev_minor),
            .ino = stx.ino,
            .size = stx.size,
            .mtime_sec = stx.mtime.sec,
            .mtime_nsec = stx.mtime.nsec,
            .ctime_sec = stx.ctime.sec,
            .ctime_nsec = stx.ctime.nsec,
        };
    } else {
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.FileReadFailed;
        if ((@as(u32, @intCast(st.mode)) & std.posix.S.IFMT) != std.posix.S.IFREG) return error.PathEscapesAllowlist;
        if (st.size < 0) return error.FileReadFailed;
        const size_u64: u64 = @intCast(st.size);
        if (max_bytes_opt) |max_bytes| {
            if (size_u64 > max_bytes) {
                if (is_blob_ceiling) if (ceiling_out) |ce| {
                    ce.* = .{
                        .kind = .blob,
                        .required_bytes = size_u64,
                        .limit_bytes = max_bytes,
                        .hard_max_bytes = HARD_MAX_PAGE_BYTES,
                    };
                };
                return error.SizeLimitExceeded;
            }
        }
        const dev_u64: u64 = switch (@typeInfo(@TypeOf(st.dev))) {
            .int => |info| if (info.signedness == .signed)
                @as(u64, @as(std.meta.Int(.unsigned, info.bits), @bitCast(st.dev)))
            else
                @as(u64, st.dev),
            else => @compileError("unexpected st.dev type"),
        };
        const mt = st.mtime();
        const ct = st.ctime();
        return .{
            .dev = dev_u64,
            .ino = @intCast(st.ino),
            .size = size_u64,
            .mtime_sec = @intCast(mt.sec),
            .mtime_nsec = @intCast(mt.nsec),
            .ctime_sec = @intCast(ct.sec),
            .ctime_nsec = @intCast(ct.nsec),
        };
    }
}

fn statDirFdIsDir(fd: std.c.fd_t) SecurityError!bool {
    if (comptime builtin.os.tag == .windows) return error.FileReadFailed;
    if (comptime builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        if (std.c.statx(fd, "", std.os.linux.AT.EMPTY_PATH, .{ .TYPE = true, .MODE = true }, &stx) != 0) {
            return error.FileReadFailed;
        }
        return (@as(u32, stx.mode) & std.posix.S.IFMT) == std.posix.S.IFDIR;
    } else {
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.FileReadFailed;
        return (@as(u32, @intCast(st.mode)) & std.posix.S.IFMT) == std.posix.S.IFDIR;
    }
}

fn openConfinedParentDirFd(
    allocator: std.mem.Allocator,
    allowed_dir: []const u8,
    req_path: []const u8,
) SecurityError!ConfinedParent {
    if (comptime builtin.os.tag == .windows) return error.FileReadFailed;
    if (allowed_dir.len == 0 or req_path.len == 0) return error.InvalidPath;
    if (std.mem.indexOfScalar(u8, allowed_dir, 0) != null or std.mem.indexOfScalar(u8, req_path, 0) != null) {
        return error.InvalidPath;
    }
    if (req_path[0] == '~' or std.mem.indexOfScalar(u8, req_path, '\\') != null or req_path[req_path.len - 1] == '/') {
        return error.PathEscapesAllowlist;
    }

    const root_z = allocator.dupeSentinel(u8, allowed_dir, 0) catch return error.OutOfMemory;
    defer allocator.free(root_z);

    var dir_fd = std.c.open(root_z.ptr, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, @as(std.c.mode_t, 0));
    if (dir_fd < 0) {
        const err_no = std.c._errno().*;
        if (err_no == @backingInt(std.c.E.NOTDIR) or err_no == @backingInt(std.c.E.ACCES) or err_no == @backingInt(std.c.E.LOOP)) {
            return error.PathEscapesAllowlist;
        }
        return error.FileReadFailed;
    }
    errdefer if (dir_fd >= 0) {
        _ = std.c.close(dir_fd);
    };
    if (!try statDirFdIsDir(dir_fd)) return error.PathEscapesAllowlist;

    var rel: ?[]const u8 = null;
    if (req_path[0] == '/') {
        var raw_root_len = allowed_dir.len;
        while (raw_root_len > 1 and allowed_dir[raw_root_len - 1] == '/') raw_root_len -= 1;
        if (raw_root_len == 1 and allowed_dir[0] == '/') {
            rel = req_path[1..];
        } else if (allowed_dir[0] == '/' and
            req_path.len > raw_root_len and
            std.mem.eql(u8, req_path[0..raw_root_len], allowed_dir[0..raw_root_len]) and
            req_path[raw_root_len] == '/')
        {
            rel = req_path[raw_root_len + 1 ..];
        } else {
            var resolved_buf: [std.fs.max_path_bytes]u8 = undefined;
            if (std.c.realpath(root_z.ptr, &resolved_buf)) |rp| {
                const canon_full = std.mem.span(rp);
                var canon_len = canon_full.len;
                while (canon_len > 1 and canon_full[canon_len - 1] == '/') canon_len -= 1;
                if (canon_len == 1 and canon_full[0] == '/') {
                    rel = req_path[1..];
                } else if (req_path.len > canon_len and
                    std.mem.eql(u8, req_path[0..canon_len], canon_full[0..canon_len]) and
                    req_path[canon_len] == '/')
                {
                    rel = req_path[canon_len + 1 ..];
                }
            }
        }
        if (rel == null or rel.?.len == 0) return error.PathEscapesAllowlist;
    } else {
        rel = req_path;
    }

    var rest = rel.?;
    while (rest.len > 0) {
        const slash_idx = std.mem.indexOfScalar(u8, rest, '/');
        const comp = if (slash_idx) |si| rest[0..si] else rest;
        const is_last = (slash_idx == null);
        if (comp.len == 0 or comp.len >= 256) return error.PathEscapesAllowlist;
        if (std.mem.eql(u8, comp, ".") or std.mem.eql(u8, comp, "..")) return error.PathEscapesAllowlist;

        if (!is_last) {
            var comp_buf: [256]u8 = undefined;
            @memcpy(comp_buf[0..comp.len], comp);
            comp_buf[comp.len] = 0;
            const comp_z: [*:0]const u8 = @ptrCast(&comp_buf);
            const next_fd = std.c.openat(
                dir_fd,
                comp_z,
                .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true },
                @as(std.c.mode_t, 0),
            );
            if (next_fd < 0) {
                const err_no = std.c._errno().*;
                if (err_no == @backingInt(std.c.E.LOOP) or err_no == @backingInt(std.c.E.NOTDIR) or err_no == @backingInt(std.c.E.ACCES)) {
                    return error.PathEscapesAllowlist;
                }
                return error.FileReadFailed;
            }
            _ = std.c.close(dir_fd);
            dir_fd = next_fd;
            rest = rest[slash_idx.? + 1 ..];
            if (rest.len == 0) return error.PathEscapesAllowlist;
        } else {
            var out: ConfinedParent = .{
                .dir_fd = dir_fd,
                .leaf_buf = undefined,
                .leaf_len = comp.len,
            };
            @memcpy(out.leaf_buf[0..comp.len], comp);
            out.leaf_buf[comp.len] = 0;
            dir_fd = -1;
            return out;
        }
    }
    return error.PathEscapesAllowlist;
}

/// Open a leaf inside pinned `dir_fd` with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`
/// and fstat the open descriptor (enforcing `S_ISREG`, live readability, and `max_bytes`)
/// without reading any file contents.
fn statLeafInDirFd(
    dir_fd: std.c.fd_t,
    leaf: []const u8,
    max_bytes: usize,
    optional: bool,
    is_blob_ceiling: bool,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!?FileStatIdentity {
    if (leaf.len == 0 or leaf.len >= 256 or std.mem.indexOfScalar(u8, leaf, 0) != null) return error.InvalidPath;
    var leaf_buf: [256]u8 = undefined;
    @memcpy(leaf_buf[0..leaf.len], leaf);
    leaf_buf[leaf.len] = 0;
    const leaf_z: [*:0]const u8 = @ptrCast(&leaf_buf);

    const leaf_fd = std.c.openat(
        dir_fd,
        leaf_z,
        .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true },
        @as(std.c.mode_t, 0),
    );
    if (leaf_fd < 0) {
        const err_no = std.c._errno().*;
        if (optional and err_no == @backingInt(std.c.E.NOENT)) return null;
        if (err_no == @backingInt(std.c.E.LOOP) or
            err_no == @backingInt(std.c.E.ACCES) or
            err_no == @backingInt(std.c.E.PERM) or
            err_no == @backingInt(std.c.E.ISDIR) or
            err_no == @backingInt(std.c.E.NOTDIR) or
            err_no == @backingInt(std.c.E.NXIO) or
            err_no == @backingInt(std.c.E.OPNOTSUPP))
        {
            return error.PathEscapesAllowlist;
        }
        return error.FileReadFailed;
    }
    defer _ = std.c.close(leaf_fd);
    return try statFdIdentity(leaf_fd, max_bytes, is_blob_ceiling, ceiling_out);
}

const LeafReadWithId = struct {
    bytes: []u8,
    stable_id: ?FileStatIdentity,
};

fn readLeafInDirFdWithId(
    allocator: std.mem.Allocator,
    dir_fd: std.c.fd_t,
    leaf: []const u8,
    max_bytes: usize,
    optional: bool,
    is_blob_ceiling: bool,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!?LeafReadWithId {
    if (leaf.len == 0 or leaf.len >= 256 or std.mem.indexOfScalar(u8, leaf, 0) != null) return error.InvalidPath;
    if (max_bytes == 0 or max_bytes > HARD_MAX_PAGE_BYTES) return error.SizeLimitExceeded;
    var leaf_buf: [256]u8 = undefined;
    @memcpy(leaf_buf[0..leaf.len], leaf);
    leaf_buf[leaf.len] = 0;
    const leaf_z: [*:0]const u8 = @ptrCast(&leaf_buf);

    const leaf_fd = std.c.openat(
        dir_fd,
        leaf_z,
        .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true },
        @as(std.c.mode_t, 0),
    );
    if (leaf_fd < 0) {
        const err_no = std.c._errno().*;
        if (optional and err_no == @backingInt(std.c.E.NOENT)) return null;
        if (err_no == @backingInt(std.c.E.LOOP) or
            err_no == @backingInt(std.c.E.ACCES) or
            err_no == @backingInt(std.c.E.PERM) or
            err_no == @backingInt(std.c.E.ISDIR) or
            err_no == @backingInt(std.c.E.NOTDIR) or
            err_no == @backingInt(std.c.E.NXIO) or
            err_no == @backingInt(std.c.E.OPNOTSUPP))
        {
            return error.PathEscapesAllowlist;
        }
        return error.FileReadFailed;
    }
    defer _ = std.c.close(leaf_fd);

    const id_pre = try statFdIdentity(leaf_fd, max_bytes, is_blob_ceiling, ceiling_out);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    if (id_pre.size > 0) {
        out.ensureTotalCapacity(allocator, @intCast(id_pre.size)) catch return error.OutOfMemory;
    }

    var chunk: [16384]u8 = undefined;
    while (true) {
        const n = std.c.read(leaf_fd, &chunk, chunk.len);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.FileReadFailed;
        }
        if (n == 0) break;
        const nu: usize = @intCast(n);
        if (nu > max_bytes - out.items.len) {
            if (is_blob_ceiling) if (ceiling_out) |ce| {
                const observed: u64 = @as(u64, out.items.len) + @as(u64, nu);
                if (statFdIdentity(leaf_fd, null, false, null)) |post| {
                    ce.* = .{
                        .kind = .blob,
                        .required_bytes = @max(observed, post.size),
                        .limit_bytes = max_bytes,
                        .hard_max_bytes = HARD_MAX_PAGE_BYTES,
                    };
                } else |_| {}
            };
            return error.SizeLimitExceeded;
        }
        out.appendSlice(allocator, chunk[0..nu]) catch return error.OutOfMemory;
    }

    const id_post_opt: ?FileStatIdentity = statFdIdentity(leaf_fd, max_bytes, false, null) catch null;
    const bytes = out.toOwnedSlice(allocator) catch return error.OutOfMemory;
    const stable_id: ?FileStatIdentity = if (id_post_opt) |id_post|
        if (id_pre.eql(id_post) and bytes.len == id_post.size) id_post else null
    else
        null;
    return .{ .bytes = bytes, .stable_id = stable_id };
}

fn stemLenOfLeaf(leaf: []const u8) usize {
    if (std.mem.lastIndexOfScalar(u8, leaf, '.')) |dot| {
        if (dot > 0) return dot;
    }
    return leaf.len;
}

/// Confined POSIX regular-file read (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`,
/// component-wise `openat(..., O_NOFOLLOW)`, `fstat(S_ISREG)`, and strict `max_bytes` cap).
pub fn readFileConfined(
    allocator: std.mem.Allocator,
    allowed_dirs: []const []const u8,
    req_path: []const u8,
    max_bytes: usize,
) SecurityError!ConfinedRead {
    if (allowed_dirs.len == 0) return error.DiskLoadingDisabled;
    try validatePathSyntax(req_path);
    if (max_bytes == 0 or max_bytes > HARD_MAX_PAGE_BYTES) return error.SizeLimitExceeded;

    var saw_security = false;
    var saw_size_limit = false;
    for (allowed_dirs) |dir| {
        if (dir.len == 0) continue;
        if (std.mem.indexOfScalar(u8, dir, 0) != null) continue;
        var parent = openConfinedParentDirFd(allocator, dir, req_path) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (err == error.PathEscapesAllowlist or err == error.InvalidPath) saw_security = true;
            continue;
        };
        defer parent.close();

        const res = readLeafInDirFdWithId(allocator, parent.dir_fd, parent.leafSlice(), max_bytes, false, false, null) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (err == error.SizeLimitExceeded) saw_size_limit = true;
            if (err == error.PathEscapesAllowlist) saw_security = true;
            continue;
        };
        if (res) |r| {
            return .{ .bytes = r.bytes, .matched_dir = dir };
        }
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
    var parent = openConfinedParentDirFd(allocator, allowed_dir, rel_path) catch |err| {
        return switch (err) {
            error.OutOfMemory, error.PathEscapesAllowlist, error.InvalidPath => err,
            else => null,
        };
    };
    defer parent.close();
    const res = try readLeafInDirFdWithId(allocator, parent.dir_fd, parent.leafSlice(), max_bytes, true, false, null);
    return if (res) |r| r.bytes else null;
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
    return verifyPageAndManifestWithCeiling(allocator, page_bytes, manifest_json, raw_bytes, policy, null);
}

pub fn verifyPageAndManifestWithCeiling(
    allocator: std.mem.Allocator,
    page_bytes: []u8,
    manifest_json: ?[]const u8,
    raw_bytes: ?[]const u8,
    policy: Policy,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!VerifiedPage {
    const eff_max_page = try resolveMaxBlobBytes(policy.max_page_bytes);
    if (page_bytes.len == 0) return error.SizeLimitExceeded;
    if (page_bytes.len > eff_max_page) {
        if (ceiling_out) |ce| {
            ce.* = .{
                .kind = .blob,
                .required_bytes = page_bytes.len,
                .limit_bytes = eff_max_page,
                .hard_max_bytes = HARD_MAX_PAGE_BYTES,
            };
        }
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
    out.manifest_sha256 = computeSha256Hex(mjson);
    if (raw_bytes) |rb| out.raw_sha256 = computeSha256Hex(rb);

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

/// Confine, open (`O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`), and fstat a MongrelKV
/// page bundle (`page`, optional sibling `.raw`, optional sibling `.manifest.json`) via a single
/// pinned parent `dirfd`, enforcing `S_ISREG` and blob ceiling WITHOUT reading page bytes.
pub fn statConfinedBundle(
    allocator: std.mem.Allocator,
    req_path: []const u8,
    policy: Policy,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!BundleStatIdentity {
    if (policy.allowed_dirs.len == 0) return error.DiskLoadingDisabled;
    try validatePathSyntax(req_path);
    const max_page_bytes = try resolveMaxBlobBytes(policy.max_page_bytes);
    const max_manifest_bytes = @min(policy.max_manifest_bytes, MAX_MANIFEST_BYTES);

    var last_err: ?SecurityError = null;
    for (policy.allowed_dirs) |root| {
        if (root.len == 0 or std.mem.indexOfScalar(u8, root, 0) != null) continue;
        var parent = openConfinedParentDirFd(allocator, root, req_path) catch |err| {
            switch (err) {
                error.OutOfMemory, error.SizeLimitExceeded => return err,
                error.PathEscapesAllowlist, error.InvalidPath => {
                    last_err = err;
                    continue;
                },
                else => {
                    if (last_err == null) last_err = err;
                    continue;
                },
            }
        };
        defer parent.close();

        const leaf = parent.leafSlice();
        const page_id = (statLeafInDirFd(parent.dir_fd, leaf, max_page_bytes, false, true, ceiling_out) catch |err| {
            switch (err) {
                error.OutOfMemory, error.SizeLimitExceeded, error.PathEscapesAllowlist => return err,
                else => {
                    if (last_err == null) last_err = err;
                    continue;
                },
            }
        }) orelse continue;

        if (page_id.size == 0) return error.SizeLimitExceeded;

        var out: BundleStatIdentity = .{ .page = page_id };
        const stem_len = stemLenOfLeaf(leaf);
        var sidecar_buf: [300]u8 = undefined;

        if (stem_len + 4 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..stem_len], leaf[0..stem_len]);
            @memcpy(sidecar_buf[stem_len..][0..4], ".raw");
            if (try statLeafInDirFd(parent.dir_fd, sidecar_buf[0 .. stem_len + 4], max_page_bytes, true, true, ceiling_out)) |rid| {
                out.has_raw = true;
                out.raw = rid;
            }
        }

        const mf_cap = if (max_manifest_bytes == 0) MAX_MANIFEST_BYTES else max_manifest_bytes;
        if (stem_len + 14 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..stem_len], leaf[0..stem_len]);
            @memcpy(sidecar_buf[stem_len..][0..14], ".manifest.json");
            if (try statLeafInDirFd(parent.dir_fd, sidecar_buf[0 .. stem_len + 14], mf_cap, true, false, null)) |mid| {
                out.has_manifest = true;
                out.manifest = mid;
            }
        }
        if (!out.has_manifest and stem_len != leaf.len and leaf.len + 14 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..leaf.len], leaf);
            @memcpy(sidecar_buf[leaf.len..][0..14], ".manifest.json");
            if (try statLeafInDirFd(parent.dir_fd, sidecar_buf[0 .. leaf.len + 14], mf_cap, true, false, null)) |mid| {
                out.has_manifest = true;
                out.manifest = mid;
            }
        }

        return out;
    }
    return last_err orelse error.FileReadFailed;
}

/// Read a confined bundle (`page`, optional `.manifest.json`, optional `.raw`) via a single pinned `dirfd`
/// with pre/post `fstat(fd)` stability checks and compute SHA-256 + IEEE CRC32 once before manifest verification.
pub fn readConfinedBundleRaw(
    allocator: std.mem.Allocator,
    req_path: []const u8,
    policy: Policy,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!ConfinedBundleRaw {
    if (policy.allowed_dirs.len == 0) return error.DiskLoadingDisabled;
    try validatePathSyntax(req_path);
    const max_page_bytes = try resolveMaxBlobBytes(policy.max_page_bytes);
    const max_manifest_bytes = @min(policy.max_manifest_bytes, MAX_MANIFEST_BYTES);

    var last_err: ?SecurityError = null;
    for (policy.allowed_dirs) |root| {
        if (root.len == 0 or std.mem.indexOfScalar(u8, root, 0) != null) continue;
        var parent = openConfinedParentDirFd(allocator, root, req_path) catch |err| {
            switch (err) {
                error.OutOfMemory, error.SizeLimitExceeded => return err,
                error.PathEscapesAllowlist, error.InvalidPath => {
                    last_err = err;
                    continue;
                },
                else => {
                    if (last_err == null) last_err = err;
                    continue;
                },
            }
        };
        defer parent.close();

        const leaf = parent.leafSlice();
        const page_res = (readLeafInDirFdWithId(allocator, parent.dir_fd, leaf, max_page_bytes, false, true, ceiling_out) catch |err| {
            switch (err) {
                error.OutOfMemory, error.SizeLimitExceeded, error.PathEscapesAllowlist => return err,
                else => {
                    if (last_err == null) last_err = err;
                    continue;
                },
            }
        }) orelse continue;

        var page_bytes = page_res.bytes;
        errdefer if (page_bytes.len > 0) allocator.free(page_bytes);
        if (page_bytes.len == 0) return error.SizeLimitExceeded;
        if (page_bytes.len > max_page_bytes) {
            if (ceiling_out) |ce| {
                ce.* = .{
                    .kind = .blob,
                    .required_bytes = page_bytes.len,
                    .limit_bytes = max_page_bytes,
                    .hard_max_bytes = HARD_MAX_PAGE_BYTES,
                };
            }
            return error.SizeLimitExceeded;
        }

        var all_stable = page_res.stable_id != null;
        var bundle_id: BundleStatIdentity = .{
            .page = page_res.stable_id orelse .{},
        };

        const stem_len = stemLenOfLeaf(leaf);
        var sidecar_buf: [300]u8 = undefined;

        var raw_copy: ?[]u8 = null;
        errdefer if (raw_copy) |r| allocator.free(r);
        var raw_sha: ?[64]u8 = null;
        if (stem_len + 4 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..stem_len], leaf[0..stem_len]);
            @memcpy(sidecar_buf[stem_len..][0..4], ".raw");
            if (try readLeafInDirFdWithId(allocator, parent.dir_fd, sidecar_buf[0 .. stem_len + 4], max_page_bytes, true, true, ceiling_out)) |rres| {
                raw_copy = rres.bytes;
                raw_sha = computeSha256Hex(rres.bytes);
                if (rres.stable_id) |rid| {
                    bundle_id.has_raw = true;
                    bundle_id.raw = rid;
                } else {
                    all_stable = false;
                }
            }
        }

        const mf_cap = if (max_manifest_bytes == 0) MAX_MANIFEST_BYTES else max_manifest_bytes;
        var manifest_copy: ?[]u8 = null;
        errdefer if (manifest_copy) |m| allocator.free(m);
        var manifest_sha: ?[64]u8 = null;
        if (stem_len + 14 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..stem_len], leaf[0..stem_len]);
            @memcpy(sidecar_buf[stem_len..][0..14], ".manifest.json");
            if (try readLeafInDirFdWithId(allocator, parent.dir_fd, sidecar_buf[0 .. stem_len + 14], mf_cap, true, false, null)) |mres| {
                manifest_copy = mres.bytes;
                manifest_sha = computeSha256Hex(mres.bytes);
                if (mres.stable_id) |mid| {
                    bundle_id.has_manifest = true;
                    bundle_id.manifest = mid;
                } else {
                    all_stable = false;
                }
            }
        }
        if (manifest_copy == null and stem_len != leaf.len and leaf.len + 14 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..leaf.len], leaf);
            @memcpy(sidecar_buf[leaf.len..][0..14], ".manifest.json");
            if (try readLeafInDirFdWithId(allocator, parent.dir_fd, sidecar_buf[0 .. leaf.len + 14], mf_cap, true, false, null)) |mres| {
                manifest_copy = mres.bytes;
                manifest_sha = computeSha256Hex(mres.bytes);
                if (mres.stable_id) |mid| {
                    bundle_id.has_manifest = true;
                    bundle_id.manifest = mid;
                } else {
                    all_stable = false;
                }
            }
        }

        const out_page = page_bytes;
        page_bytes = &.{};
        return .{
            .page_bytes = out_page,
            .page_crc32 = computeCrc32(out_page),
            .page_sha256 = computeSha256Hex(out_page),
            .manifest_json = manifest_copy,
            .manifest_sha256 = manifest_sha,
            .raw_bytes = raw_copy,
            .raw_sha256 = raw_sha,
            .stable_bundle_id = if (all_stable) bundle_id else null,
        };
    }
    return last_err orelse error.FileReadFailed;
}

/// Load a MongrelKV page from an allowlisted directory via a single pinned parent `dirfd`
/// with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, pre/post `fstat` stability tracking, and
/// fail-closed verification under `policy`.
pub fn loadConfinedPage(
    allocator: std.mem.Allocator,
    req_path: []const u8,
    policy: Policy,
) SecurityError!VerifiedPage {
    return loadConfinedPageWithCeiling(allocator, req_path, policy, null);
}

pub fn loadConfinedPageWithCeiling(
    allocator: std.mem.Allocator,
    req_path: []const u8,
    policy: Policy,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!VerifiedPage {
    const raw = try readConfinedBundleRaw(allocator, req_path, policy, ceiling_out);
    var page_owned = true;
    defer {
        if (page_owned and raw.page_bytes.len > 0) allocator.free(raw.page_bytes);
        if (raw.manifest_json) |m| allocator.free(m);
        if (raw.raw_bytes) |r| allocator.free(r);
    }
    var verified = try verifyPageAndManifestWithCeiling(
        allocator,
        raw.page_bytes,
        raw.manifest_json,
        raw.raw_bytes,
        policy,
        ceiling_out,
    );
    page_owned = false;
    verified.stable_bundle_id = raw.stable_bundle_id;
    return verified;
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
    return loadInlinePageBase64WithCeiling(allocator, b64, manifest_json, raw_bytes, policy, null);
}

pub fn loadInlinePageBase64WithCeiling(
    allocator: std.mem.Allocator,
    b64: []const u8,
    manifest_json: ?[]const u8,
    raw_bytes: ?[]const u8,
    policy: Policy,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!VerifiedPage {
    if (!policy.allow_inline_pages) return error.InlineLoadingDisabled;
    const eff_max_page = try resolveMaxBlobBytes(policy.max_page_bytes);
    const eff_max_inline = try resolveMaxBlobBytes(policy.max_inline_bytes);
    const max_blob = @min(eff_max_page, eff_max_inline);
    if (manifest_json) |mjson| {
        if (mjson.len > policy.max_manifest_bytes or mjson.len > MAX_MANIFEST_BYTES) {
            return error.SizeLimitExceeded;
        }
        if (policy.hmac_key == null) return error.UnsignedClientManifest;
    }
    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return error.InvalidBase64;
    if (dec_len == 0) return error.SizeLimitExceeded;
    if (dec_len > max_blob) {
        if (ceiling_out) |ce| {
            const exceeds_inline = dec_len > eff_max_inline;
            const exceeds_page = dec_len > eff_max_page;
            const inline_explicit = policy.max_inline_bytes != null;
            const page_explicit = policy.max_page_bytes != null;
            const source: BlobCeilingSource = if (exceeds_inline and exceeds_page) blk: {
                if (inline_explicit and page_explicit) break :blk .inline_explicit_and_page_explicit_limits;
                if (inline_explicit) break :blk .inline_explicit_and_page_env_limits;
                if (page_explicit) break :blk .inline_env_and_page_explicit_limits;
                break :blk .inline_env_and_page_env_limits;
            } else if (exceeds_inline) blk: {
                break :blk if (inline_explicit) .inline_explicit_limit else .inline_env_limit;
            } else blk: {
                break :blk if (page_explicit) .page_explicit_limit else .page_limit;
            };
            ce.* = .{
                .kind = .blob,
                .required_bytes = dec_len,
                .limit_bytes = max_blob,
                .hard_max_bytes = HARD_MAX_PAGE_BYTES,
                .blob_source = source,
            };
        }
        return error.SizeLimitExceeded;
    }
    const bytes = allocator.alloc(u8, dec_len) catch return error.OutOfMemory;
    errdefer allocator.free(bytes);
    std.base64.standard.Decoder.decode(bytes, b64) catch return error.InvalidBase64;
    return verifyPageAndManifestWithCeiling(allocator, bytes, manifest_json, raw_bytes, policy, ceiling_out);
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
