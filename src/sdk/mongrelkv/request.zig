//! Pure HTTP request-body parser and fail-closed validator for MongrelKV requests
//! (`mongrel_kv_page`, `mongrel_kv_pos_offset`, `mongrel_kv_system_prompt_sha256`,
//! `mongrel_kv_base_fingerprint`, inline opt-in, and system-prompt provenance binding).
//! MLX-free so every server validation rule runs hermetically in `zig build mongrelkv-test`.

const std = @import("std");
const security = @import("security.zig");
const page_mod = @import("page.zig");

pub const LaunchConfig = struct {
    arena: std.heap.ArenaAllocator,
    allowed_dirs: []const []const u8 = &.{},
    hmac_key: ?[]u8 = null,
    expected_system_prompt_sha256: ?[]const u8 = null,
    expected_base_fingerprint: ?[]const u8 = null,
    allow_inline_pages: bool = false,
    immutable_page_cache: bool = false,
    max_inline_bytes: usize = security.MAX_PAGE_BYTES,

    pub fn deinit(self: *LaunchConfig) void {
        if (self.hmac_key) |k| std.crypto.secureZero(u8, k);
        self.arena.deinit();
    }
};

/// Build a deterministic salted prefix-cache token sequence for a pure-GQA MongrelKV request:
/// `full_prompt[0..pos_offset] ++ [sentinel; n_tokens] ++ full_prompt[pos_offset..]`.
/// Paired with the slot's non-zero salted `KVQuantConfig.variant`, this gives independent queries
/// sharing a pure-GQA page warm prefix reuse and partial-overlap slice-injection with strict
/// tenant/page isolation from standard requests.
pub fn buildSaltedPrefixKey(
    allocator: std.mem.Allocator,
    full_prompt: []const u32,
    pos_offset: u32,
    n_tokens: u32,
    page_sha256: []const u8,
) ![]u32 {
    const off: usize = pos_offset;
    const nt: usize = n_tokens;
    if (off > full_prompt.len) return error.InvalidPosOffset;
    const total = try std.math.add(usize, full_prompt.len, nt);
    const out = try allocator.alloc(u32, total);
    const h = std.hash.Wyhash.hash(0x4d4b_5653_414c_5401, page_sha256);
    const sentinel: u32 = 0xF000_0000 | @as(u32, @truncate(h & 0x0FFF_FFFF));
    @memcpy(out[0..off], full_prompt[0..off]);
    @memset(out[off .. off + nt], sentinel);
    @memcpy(out[off + nt ..], full_prompt[off..]);
    return out;
}

const BaseFpEntry = struct {
    occupied: bool = false,
    dir_len: usize = 0,
    dir_buf: [512]u8 = undefined,
    state: enum { absent, valid, invalid } = .absent,
    fp: security.ModelBaseFingerprint = .{},
    last_used: u64 = 0,
};

var g_base_fp_mu: std.atomic.Mutex = .unlocked;
var g_base_fp_entries: [32]BaseFpEntry = @splat(.{});
var g_base_fp_clock: u64 = 0;
var g_base_fp_disk_reads: std.atomic.Value(u64) = .init(0);

fn lockBaseFp() void {
    while (!g_base_fp_mu.tryLock()) std.atomic.spinLoopHint();
}

/// Read `mindfall_base_fingerprint.json` once per model directory and cache the parsed result
/// across requests so hot MongrelKV calls avoid per-request filesystem + JSON reads.
pub fn getCachedBaseFingerprint(allocator: std.mem.Allocator, model_dir: []const u8) !?security.ModelBaseFingerprint {
    if (model_dir.len == 0) return null;
    if (model_dir.len > 512) {
        _ = g_base_fp_disk_reads.fetchAdd(1, .monotonic);
        return security.readBaseFingerprintFromDir(allocator, model_dir);
    }
    lockBaseFp();
    for (&g_base_fp_entries) |*e| {
        if (e.occupied and e.dir_len == model_dir.len and std.mem.eql(u8, e.dir_buf[0..e.dir_len], model_dir)) {
            g_base_fp_clock += 1;
            e.last_used = g_base_fp_clock;
            const st = e.state;
            const fp = e.fp;
            g_base_fp_mu.unlock();
            return switch (st) {
                .absent => null,
                .valid => fp,
                .invalid => error.InvalidBaseFingerprint,
            };
        }
    }
    g_base_fp_mu.unlock();

    _ = g_base_fp_disk_reads.fetchAdd(1, .monotonic);
    const probed = security.readBaseFingerprintFromDir(allocator, model_dir);

    lockBaseFp();
    defer g_base_fp_mu.unlock();
    var target: *BaseFpEntry = &g_base_fp_entries[0];
    var oldest: u64 = std.math.maxInt(u64);
    for (&g_base_fp_entries) |*e| {
        if (e.occupied and e.dir_len == model_dir.len and std.mem.eql(u8, e.dir_buf[0..e.dir_len], model_dir)) {
            target = e;
            break;
        }
        if (!e.occupied) {
            target = e;
            break;
        }
        if (e.last_used < oldest) {
            oldest = e.last_used;
            target = e;
        }
    }
    g_base_fp_clock += 1;
    target.occupied = true;
    target.dir_len = model_dir.len;
    @memcpy(target.dir_buf[0..model_dir.len], model_dir);
    target.last_used = g_base_fp_clock;
    if (probed) |opt_fp| {
        if (opt_fp) |fp| {
            target.state = .valid;
            target.fp = fp;
        } else {
            target.state = .absent;
            target.fp = .{};
        }
        return opt_fp;
    } else |err| {
        target.state = .invalid;
        target.fp = .{};
        return err;
    }
}

pub fn invalidateBaseFingerprintCache(model_dir: []const u8) void {
    if (model_dir.len == 0 or model_dir.len > 512) return;
    lockBaseFp();
    defer g_base_fp_mu.unlock();
    for (&g_base_fp_entries) |*e| {
        if (e.occupied and e.dir_len == model_dir.len and std.mem.eql(u8, e.dir_buf[0..e.dir_len], model_dir)) {
            e.occupied = false;
            e.dir_len = 0;
        }
    }
}

pub fn clearBaseFingerprintCache() void {
    lockBaseFp();
    defer g_base_fp_mu.unlock();
    for (&g_base_fp_entries) |*e| e.* = .{};
    g_base_fp_clock = 0;
}

pub fn baseFingerprintDiskReadCount() u64 {
    return g_base_fp_disk_reads.load(.monotonic);
}

pub const Rejection = struct {
    status: []const u8 = "400 Bad Request",
    code: u32 = 400,
    msg: []const u8,
};

/// Ownership-tracked staged page + scheduler-pinned integrity digests carried from HTTP validation to the engine slot.
pub const PreparedRequest = struct {
    allocator: std.mem.Allocator,
    staged: page_mod.StagedHydration,
    pinned_sha256: [64]u8,
    pinned_crc32: u32,

    pub fn deinit(self: *PreparedRequest) void {
        const a = self.allocator;
        self.staged.deinit();
        a.destroy(self);
    }
};

/// Fast zero-allocation probe returning true iff the request JSON carries any `mongrel_kv_*` field.
/// Enables a true zero-overhead bypass on standard non-MongrelKV requests before reading model config.
pub fn hasAnyField(root: std.json.ObjectMap) bool {
    return root.get("mongrel_kv_page") != null or
        root.get("mongrel_kv_page_b64") != null or
        root.get("mongrel_kv_pos_offset") != null or
        root.get("mongrel_kv_system_prompt_sha256") != null or
        root.get("mongrel_kv_base_fingerprint") != null or
        root.get("mongrel_kv_expected_crc32") != null or
        root.get("mongrel_kv_expected_sha256") != null or
        root.get("mongrel_kv_tenant_id") != null or
        root.get("mongrel_kv_manifest_json") != null;
}

/// Extract the effective system prompt text from OpenAI `messages`, Anthropic `system`,
/// or Responses `instructions` + `input` (`system`/`developer` items).
/// Fails closed with `error.MalformedSystemPrompt` on any non-text or malformed system prompt content block so
/// multimodal/malformed blocks can never silently hash as empty or partial text.
pub fn extractEffectiveSystemPrompt(allocator: std.mem.Allocator, root: std.json.ObjectMap) error{ MalformedSystemPrompt, OutOfMemory }![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    if (root.get("system")) |sv| {
        try appendTextValue(allocator, &out, sv);
    }
    if (root.get("instructions")) |iv| {
        if (iv != .null) {
            if (out.items.len > 0) try out.append(allocator, '\n');
            try appendTextValue(allocator, &out, iv);
        }
    }
    if (root.get("messages")) |mv| {
        if (mv != .array) return error.MalformedSystemPrompt;
        try appendRoleMessages(allocator, &out, mv.array.items);
    }
    if (root.get("input")) |inv| {
        if (inv == .array) {
            try appendRoleMessages(allocator, &out, inv.array.items);
        }
    }
    return out.toOwnedSlice(allocator);
}

fn appendRoleMessages(allocator: std.mem.Allocator, out: *std.ArrayList(u8), items: []const std.json.Value) error{ MalformedSystemPrompt, OutOfMemory }!void {
    for (items) |item| {
        if (item != .object) continue;
        const role = item.object.get("role") orelse continue;
        if (role != .string) continue;
        if (!std.mem.eql(u8, role.string, "system") and !std.mem.eql(u8, role.string, "developer")) continue;
        const cv = item.object.get("content") orelse continue;
        if (cv == .null) continue;
        if (out.items.len > 0) try out.append(allocator, '\n');
        try appendTextValue(allocator, out, cv);
    }
}

fn appendTextValue(allocator: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value) error{ MalformedSystemPrompt, OutOfMemory }!void {
    switch (v) {
        .null => {},
        .string => |s| try out.appendSlice(allocator, s),
        .array => |arr| {
            var n: usize = 0;
            for (arr.items) |part| {
                if (part != .object) return error.MalformedSystemPrompt;
                const pt = part.object.get("type") orelse return error.MalformedSystemPrompt;
                const tv = part.object.get("text") orelse return error.MalformedSystemPrompt;
                if (pt != .string or (!std.mem.eql(u8, pt.string, "text") and !std.mem.eql(u8, pt.string, "input_text")) or tv != .string) {
                    return error.MalformedSystemPrompt;
                }
                if (n > 0) try out.append(allocator, '\n');
                try out.appendSlice(allocator, tv.string);
                n += 1;
            }
        },
        else => return error.MalformedSystemPrompt,
    }
}

fn isDisabledEffortString(s: []const u8) bool {
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.ascii.eqlIgnoreCase(t, "none") or std.ascii.eqlIgnoreCase(t, "off");
}

fn isDisabledThinkingModeString(s: []const u8) bool {
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.ascii.eqlIgnoreCase(t, "disabled") or std.ascii.eqlIgnoreCase(t, "off") or std.ascii.eqlIgnoreCase(t, "none");
}

fn rejectThinkingAndReasoningControls(root: std.json.ObjectMap) ?Rejection {
    // 1. Top-level `enable_thinking`, `preserve_thinking`, and `thinking_mode`
    if (root.get("enable_thinking")) |et| switch (et) {
        .null => {},
        .bool => |b| if (b) return .{ .msg = "'enable_thinking' must be false when hydrating a MongrelKV page" },
        else => return .{ .msg = "'enable_thinking' must be boolean false when hydrating a MongrelKV page" },
    };
    if (root.get("preserve_thinking")) |pt| switch (pt) {
        .null => {},
        .bool => |b| if (b) return .{ .msg = "'preserve_thinking' must be false when hydrating a MongrelKV page" },
        else => return .{ .msg = "'preserve_thinking' must be boolean false when hydrating a MongrelKV page" },
    };
    if (root.get("thinking_mode")) |tm| switch (tm) {
        .null => {},
        .bool => |b| if (b) return .{ .msg = "'thinking_mode' must be disabled when hydrating a MongrelKV page" },
        .string => |s| if (!isDisabledThinkingModeString(s))
            return .{ .msg = "'thinking_mode' must be disabled when hydrating a MongrelKV page" },
        else => return .{ .msg = "'thinking_mode' must be disabled when hydrating a MongrelKV page" },
    };

    // 2. Top-level effort & budget controls
    const effort_keys = [_][]const u8{ "reasoning_effort", "effort", "effort_name" };
    for (effort_keys) |k| {
        if (root.get(k)) |v| switch (v) {
            .null => {},
            .string => |s| if (!isDisabledEffortString(s))
                return .{ .msg = "Reasoning/thinking effort must be disabled when hydrating a MongrelKV page" },
            else => return .{ .msg = "Reasoning/thinking effort must be disabled when hydrating a MongrelKV page" },
        };
    }
    const budget_keys = [_][]const u8{
        "reasoning_max_tokens",
        "reasoning_budget",
        "reasoning_budget_tokens",
        "thinking_budget",
        "thinking_token_budget",
        "thinking_budget_tokens",
        "max_thinking_tokens",
        "budget_tokens",
    };
    for (budget_keys) |k| {
        if (root.get(k)) |v| {
            if (v != .null) return .{ .msg = "Thinking/reasoning token budgets are forbidden when hydrating a MongrelKV page" };
        }
    }

    // 3. `chat_template_kwargs` MUST be a JSON object (if present and non-null) with all thinking controls disabled.
    if (root.get("chat_template_kwargs")) |ctk| switch (ctk) {
        .null => {},
        .object => |obj| {
            if (obj.get("enable_thinking")) |et| switch (et) {
                .null => {},
                .bool => |b| if (b) return .{ .msg = "'chat_template_kwargs.enable_thinking' must be false when hydrating a MongrelKV page" },
                else => return .{ .msg = "'chat_template_kwargs.enable_thinking' must be boolean false when hydrating a MongrelKV page" },
            };
            if (obj.get("preserve_thinking")) |pt| switch (pt) {
                .null => {},
                .bool => |b| if (b) return .{ .msg = "'chat_template_kwargs.preserve_thinking' must be false when hydrating a MongrelKV page" },
                else => return .{ .msg = "'chat_template_kwargs.preserve_thinking' must be boolean false when hydrating a MongrelKV page" },
            };
            if (obj.get("thinking_mode")) |tm| switch (tm) {
                .null => {},
                .bool => |b| if (b) return .{ .msg = "'chat_template_kwargs.thinking_mode' must be disabled with MongrelKV" },
                .string => |s| if (!isDisabledThinkingModeString(s))
                    return .{ .msg = "'chat_template_kwargs.thinking_mode' must be disabled with MongrelKV" },
                else => return .{ .msg = "'chat_template_kwargs.thinking_mode' must be disabled with MongrelKV" },
            };
            for (effort_keys) |k| {
                if (obj.get(k)) |v| switch (v) {
                    .null => {},
                    .string => |s| if (!isDisabledEffortString(s))
                        return .{ .msg = "'chat_template_kwargs' reasoning effort must be disabled when hydrating a MongrelKV page" },
                    else => return .{ .msg = "'chat_template_kwargs' reasoning effort must be disabled when hydrating a MongrelKV page" },
                };
            }
            for (budget_keys) |k| {
                if (obj.get(k)) |v| {
                    if (v != .null) return .{ .msg = "'chat_template_kwargs' thinking/reasoning budget is forbidden with MongrelKV" };
                }
            }
            if (obj.get("thinking")) |tv| switch (tv) {
                .null => {},
                .bool => |b| if (b) return .{ .msg = "'chat_template_kwargs.thinking' must be disabled with MongrelKV" },
                else => return .{ .msg = "'chat_template_kwargs.thinking' must be disabled with MongrelKV" },
            };
            if (obj.get("reasoning")) |rv| switch (rv) {
                .null => {},
                .bool => |b| if (b) return .{ .msg = "'chat_template_kwargs.reasoning' must be disabled with MongrelKV" },
                else => return .{ .msg = "'chat_template_kwargs.reasoning' must be disabled with MongrelKV" },
            };
        },
        else => return .{ .msg = "'chat_template_kwargs' must be a JSON object when hydrating a MongrelKV page" },
    };

    // 4. Anthropic `thinking` object: fail closed unless null, false, or `{"type":"disabled"}` with NO budget.
    if (root.get("thinking")) |tv| switch (tv) {
        .null => {},
        .bool => |b| if (b) return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" },
        .object => |obj| {
            const tt = obj.get("type") orelse return .{ .msg = "'thinking' object must explicitly set type=\"disabled\" when hydrating a MongrelKV page" };
            if (tt != .string or !std.ascii.eqlIgnoreCase(std.mem.trim(u8, tt.string, " \t\r\n"), "disabled")) {
                return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" };
            }
            if (obj.get("budget_tokens")) |bt| {
                if (bt != .null) return .{ .msg = "'thinking.budget_tokens' is forbidden when hydrating a MongrelKV page" };
            }
        },
        else => return .{ .msg = "'thinking' must be disabled when hydrating a MongrelKV page" },
    };

    // 5. Responses/OpenAI `reasoning` object: fail closed on empty `{}`, enabled!=false, non-disabled effort, or budget.
    if (root.get("reasoning")) |rv| switch (rv) {
        .null => {},
        .bool => |b| if (b) return .{ .msg = "Reasoning mode cannot be enabled when hydrating a MongrelKV page" },
        .object => |obj| {
            if (obj.count() == 0) return .{ .msg = "Empty 'reasoning' object is forbidden when hydrating a MongrelKV page" };
            if (obj.get("enabled")) |en| switch (en) {
                .null => {},
                .bool => |b| if (b) return .{ .msg = "'reasoning.enabled' must be false when hydrating a MongrelKV page" },
                else => return .{ .msg = "'reasoning.enabled' must be boolean false when hydrating a MongrelKV page" },
            };
            if (obj.get("effort")) |ef| switch (ef) {
                .null => {},
                .string => |s| if (!isDisabledEffortString(s))
                    return .{ .msg = "'reasoning.effort' must be disabled when hydrating a MongrelKV page" },
                else => return .{ .msg = "'reasoning.effort' must be disabled when hydrating a MongrelKV page" },
            };
            if (obj.get("max_tokens")) |mt| {
                if (mt != .null) return .{ .msg = "'reasoning.max_tokens' is forbidden when hydrating a MongrelKV page" };
            }
            if (obj.get("budget_tokens")) |bt| {
                if (bt != .null) return .{ .msg = "'reasoning.budget_tokens' is forbidden when hydrating a MongrelKV page" };
            }
        },
        else => return .{ .msg = "'reasoning' must be disabled when hydrating a MongrelKV page" },
    };

    // 6. Anthropic `output_config.effort` / `output_config.thinking` / `output_config.budget_tokens`
    if (root.get("output_config")) |ocv| switch (ocv) {
        .null => {},
        .object => |obj| {
            if (obj.get("effort")) |ef| switch (ef) {
                .null => {},
                .string => |s| if (!isDisabledEffortString(s))
                    return .{ .msg = "'output_config.effort' must be disabled when hydrating a MongrelKV page" },
                else => return .{ .msg = "'output_config.effort' must be disabled when hydrating a MongrelKV page" },
            };
            if (obj.get("thinking")) |ot| switch (ot) {
                .null => {},
                .bool => |b| if (b) return .{ .msg = "'output_config.thinking' must be disabled when hydrating a MongrelKV page" },
                .object => |tobj| {
                    const tt = tobj.get("type") orelse return .{ .msg = "'output_config.thinking' must set type=\"disabled\"" };
                    if (tt != .string or !std.ascii.eqlIgnoreCase(std.mem.trim(u8, tt.string, " \t\r\n"), "disabled")) {
                        return .{ .msg = "'output_config.thinking' must be disabled when hydrating a MongrelKV page" };
                    }
                    if (tobj.get("budget_tokens")) |bt| {
                        if (bt != .null) return .{ .msg = "'output_config.thinking.budget_tokens' is forbidden with MongrelKV" };
                    }
                },
                else => return .{ .msg = "'output_config.thinking' must be disabled when hydrating a MongrelKV page" },
            };
            if (obj.get("budget_tokens")) |bt| {
                if (bt != .null) return .{ .msg = "'output_config.budget_tokens' is forbidden when hydrating a MongrelKV page" };
            }
        },
        else => {},
    };

    return null;
}

/// Fail-closed validation and Phase-1 CPU staging of a request body (defaults to `is_completions = false`).
pub fn prepareForRequest(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    model_dir: ?[]const u8,
    is_embedded_engine: bool,
    has_media: bool,
    out_prepared: *?*PreparedRequest,
) ?Rejection {
    return prepareForRequestWithEndpoint(
        allocator,
        root,
        launch_cfg,
        geo,
        model_dir,
        is_embedded_engine,
        has_media,
        false,
        out_prepared,
    );
}

/// Fail-closed validation and Phase-1 CPU staging of a request body with explicit endpoint classification.
/// On `/v1/completions` (`is_completions == true`), ANY `system_prompt_sha256` requirement (in policy,
/// request, or verified manifest — even `sha256("")`) is unconditionally rejected because `/v1/completions`
/// carries no structured system-prompt role.
pub fn prepareForRequestWithEndpoint(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    model_dir: ?[]const u8,
    is_embedded_engine: bool,
    has_media: bool,
    is_completions: bool,
    out_prepared: *?*PreparedRequest,
) ?Rejection {
    out_prepared.* = null;

    const req_page = root.get("mongrel_kv_page");
    const req_b64 = root.get("mongrel_kv_page_b64");
    const req_offset = root.get("mongrel_kv_pos_offset");
    const req_sys_sha = root.get("mongrel_kv_system_prompt_sha256");
    const req_base_fp = root.get("mongrel_kv_base_fingerprint");
    const req_crc = root.get("mongrel_kv_expected_crc32");
    const req_sha = root.get("mongrel_kv_expected_sha256");
    const req_tenant = root.get("mongrel_kv_tenant_id");
    const req_manifest = root.get("mongrel_kv_manifest_json");

    const has_any = req_page != null or req_b64 != null or req_offset != null or
        req_sys_sha != null or req_base_fp != null or req_crc != null or
        req_sha != null or req_tenant != null or req_manifest != null;
    if (!has_any) return null;

    if (is_embedded_engine) {
        return .{ .msg = "MongrelKV page hydration is only supported on native MLX models, not embedded engines" };
    }
    if (req_page != null and req_b64 != null) {
        return .{ .msg = "Specify at most one of 'mongrel_kv_page' or 'mongrel_kv_page_b64'" };
    }
    if (req_page != null and req_manifest != null) {
        return .{ .msg = "'mongrel_kv_manifest_json' is only supported with inline 'mongrel_kv_page_b64', not disk 'mongrel_kv_page'" };
    }
    if (req_page == null and req_b64 == null) {
        return .{ .msg = "MongrelKV option fields require 'mongrel_kv_page' or 'mongrel_kv_page_b64'" };
    }

    const pos_offset: u32 = if (req_offset) |ov| switch (ov) {
        .integer => |i| if (i < 0 or i > std.math.maxInt(u32))
            return .{ .msg = "'mongrel_kv_pos_offset' must be a non-negative 32-bit integer" }
        else
            @intCast(i),
        else => return .{ .msg = "'mongrel_kv_pos_offset' must be an integer >= 0" },
    } else 0;

    if (has_media and pos_offset > 0) {
        return .{ .msg = "Non-zero 'mongrel_kv_pos_offset' is not supported with multimodal inputs" };
    }

    if (rejectThinkingAndReasoningControls(root)) |rej| return rej;

    const tenant_id: []const u8 = if (req_tenant) |tv| switch (tv) {
        .string => |s| s,
        else => return .{ .msg = "'mongrel_kv_tenant_id' must be a string" },
    } else "";

    var policy: security.Policy = if (launch_cfg) |lc| .{
        .allowed_dirs = lc.allowed_dirs,
        .allow_inline_pages = lc.allow_inline_pages,
        .max_inline_bytes = lc.max_inline_bytes,
        .hmac_key = lc.hmac_key,
        .expected_system_prompt_sha256 = lc.expected_system_prompt_sha256,
        .expected_base_fingerprint = lc.expected_base_fingerprint,
    } else .{};

    var req_sys_norm: ?[64]u8 = null;
    if (req_sys_sha) |sv| {
        if (sv != .string) return .{ .msg = "'mongrel_kv_system_prompt_sha256' must be a 64-hex string" };
        req_sys_norm = security.normalizeHex64(sv.string) catch
            return .{ .msg = "'mongrel_kv_system_prompt_sha256' must be a valid 64-hex SHA-256 digest" };
        if (policy.expected_system_prompt_sha256) |srv| {
            const same = security.ctEqHex32(srv, &req_sys_norm.?) catch false;
            if (!same) return .{ .msg = "Request 'mongrel_kv_system_prompt_sha256' conflicts with server policy" };
        } else {
            policy.expected_system_prompt_sha256 = &req_sys_norm.?;
        }
    }

    var req_base_norm: ?[64]u8 = null;
    if (req_base_fp) |bv| {
        if (bv != .string) return .{ .msg = "'mongrel_kv_base_fingerprint' must be a 64-hex string" };
        req_base_norm = security.normalizeHex64(bv.string) catch
            return .{ .msg = "'mongrel_kv_base_fingerprint' must be a valid 64-hex SHA-256 digest" };
        if (policy.expected_base_fingerprint) |srv| {
            const same = security.ctEqHex32(srv, &req_base_norm.?) catch false;
            if (!same) return .{ .msg = "Request 'mongrel_kv_base_fingerprint' conflicts with server policy" };
        } else {
            policy.expected_base_fingerprint = &req_base_norm.?;
        }
    }

    var local_vo_buf: ?[64]u8 = null;
    if (model_dir) |mdir| {
        if (mdir.len > 0) {
            const local_fp = getCachedBaseFingerprint(allocator, mdir) catch
                return .{ .msg = "Invalid mindfall_base_fingerprint.json in model directory" };
            if (local_fp) |fp| {
                if (fp.vo_basis_sha256) |vo| {
                    local_vo_buf = vo;
                    if (policy.expected_base_fingerprint) |exp| {
                        const same = security.ctEqHex32(exp, &local_vo_buf.?) catch false;
                        if (!same) return .{ .msg = "Expected base_fingerprint disagrees with model mindfall_base_fingerprint.json" };
                    } else {
                        policy.expected_base_fingerprint = &local_vo_buf.?;
                    }
                }
                if (fp.is_oscar_rv_folded) |folded| {
                    policy.expected_is_oscar_rv_folded = folded;
                }
            }
        }
    }

    if (req_crc) |cv| {
        switch (cv) {
            .integer => |i| {
                if (i < 0 or i > std.math.maxInt(u32)) return .{ .msg = "'mongrel_kv_expected_crc32' out of u32 range" };
                policy.expected_crc32 = @intCast(i);
            },
            .string => |s| {
                policy.expected_crc32 = std.fmt.parseInt(u32, std.mem.trim(u8, s, " \t\r\n"), 16) catch
                    return .{ .msg = "'mongrel_kv_expected_crc32' must be a u32 integer or 8-hex string" };
            },
            else => return .{ .msg = "'mongrel_kv_expected_crc32' must be a u32 integer or hex string" },
        }
    }

    var req_sha_norm: ?[64]u8 = null;
    if (req_sha) |sv| {
        if (sv != .string) return .{ .msg = "'mongrel_kv_expected_sha256' must be a 64-hex string" };
        req_sha_norm = security.normalizeHex64(sv.string) catch
            return .{ .msg = "'mongrel_kv_expected_sha256' must be a valid 64-hex SHA-256 digest" };
        policy.expected_sha256_hex = &req_sha_norm.?;
    }

    var verified = if (req_page) |pv| blk: {
        if (pv != .string or pv.string.len == 0) {
            return .{ .msg = "'mongrel_kv_page' must be a non-empty string" };
        }
        break :blk security.loadConfinedPage(allocator, pv.string, policy) catch |err| {
            return .{ .msg = securityErrorMessage(err) };
        };
    } else blk: {
        const bv = req_b64.?;
        if (bv != .string or bv.string.len == 0) {
            return .{ .msg = "'mongrel_kv_page_b64' must be a non-empty base64 string" };
        }
        const mjson: ?[]const u8 = if (req_manifest) |mv| switch (mv) {
            .string => |s| s,
            else => return .{ .msg = "'mongrel_kv_manifest_json' must be a JSON string" },
        } else null;
        break :blk security.loadInlinePageBase64(allocator, bv.string, mjson, null, policy) catch |err| {
            return .{ .msg = securityErrorMessage(err) };
        };
    };
    defer verified.deinit(allocator);

    // Unconditionally reject `system_prompt_sha256` on `/v1/completions` (even when it equals `sha256("")`)
    // because `/v1/completions` carries no structured system-prompt role (`spec/SECURITY.md` §2.1).
    if (is_completions and (verified.system_prompt_sha256 != null or policy.expected_system_prompt_sha256 != null)) {
        return .{ .msg = "MongrelKV pages binding system_prompt_sha256 cannot be used on /v1/completions; use /v1/chat/completions, /v1/messages, or /v1/responses" };
    }

    // If the verified manifest binds a `system_prompt_sha256`, verify it also matches the effective request system prompt.
    if (verified.system_prompt_sha256) |manifest_sys| {
        const eff_sys = extractEffectiveSystemPrompt(allocator, root) catch
            return .{ .msg = "Failed to extract effective system prompt for MongrelKV verification" };
        defer allocator.free(eff_sys);
        const eff_sha = security.computeSha256Hex(eff_sys);
        const match = security.ctEqHex32(&manifest_sys, &eff_sha) catch false;
        if (!match) {
            return .{ .msg = "Effective request system prompt SHA-256 does not match MongrelKV manifest system_prompt_sha256" };
        }
    }

    if (has_media and verified.captured_token_origin != 0) {
        return .{ .msg = "Non-zero manifest captured_token_origin is not supported with multimodal inputs" };
    }

    var staged = page_mod.stageVerifiedPage(allocator, &verified, geo, .{
        .pos_offset = pos_offset,
        .tenant_id = tenant_id,
    }) catch |err| {
        return .{ .msg = hydrateErrorMessage(err) };
    };
    errdefer staged.deinit();

    if (has_media and staged.format != .mkkv) {
        return .{ .msg = "Hybrid MHSP/CHSP state pages are not supported with multimodal inputs" };
    }

    const prep = allocator.create(PreparedRequest) catch return .{ .msg = "Out of memory staging MongrelKV page" };
    prep.* = .{
        .allocator = allocator,
        .staged = staged,
        .pinned_sha256 = verified.sha256_hex,
        .pinned_crc32 = verified.crc32,
    };
    out_prepared.* = prep;
    return null;
}

pub fn securityErrorMessage(err: security.SecurityError) []const u8 {
    return switch (err) {
        error.DiskLoadingDisabled => "MongrelKV disk page loading is disabled; start server with --enable-mongrel-kv-dir",
        error.InlineLoadingDisabled => "Inline MongrelKV pages are disabled; start server with --enable-mongrel-kv-inline",
        error.InvalidPath, error.PathEscapesAllowlist => "MongrelKV page path rejected by confined path security policy",
        error.FileReadFailed => "MongrelKV page file could not be read",
        error.SizeLimitExceeded => "MongrelKV page or manifest exceeds the 256 MiB / 4 MiB ceiling",
        error.InvalidManifestJson => "MongrelKV companion manifest JSON is malformed",
        error.InvalidHmacKey => "MongrelKV manifest HMAC key is invalid or empty",
        error.ManifestHmacMismatch => "MongrelKV manifest HMAC-SHA256 verification failed",
        error.UnsignedClientManifest => "Client-supplied 'mongrel_kv_manifest_json' requires --mongrel-kv-hmac-key-file to verify HMAC-SHA256",
        error.EnableThinkingForbidden => "MongrelKV manifest enable_thinking must be false or omitted",
        error.InvalidBaseFingerprint => "MongrelKV base_fingerprint schema or boolean field is invalid",
        error.MissingRawSidecar => "MongrelKV manifest declares content_hash/checksum but .raw sidecar is missing",
        error.ContentHashMismatch => "MongrelKV .raw sidecar SHA-256 does not match manifest content_hash",
        error.CombinedChecksumMismatch => "MongrelKV combined .raw+page checksum does not match manifest checksum",
        error.Crc32Mismatch => "MongrelKV page CRC32 checksum mismatch",
        error.PageSha256Mismatch => "MongrelKV page SHA-256 digest mismatch",
        error.MissingManifestProvenance => "MongrelKV provenance policy requires a verified companion manifest",
        error.SystemPromptSha256Mismatch => "MongrelKV manifest system_prompt_sha256 does not match expected digest",
        error.BaseFingerprintMismatch => "MongrelKV manifest vo_basis_sha256 does not match expected base fingerprint",
        error.OscarFoldedMismatch => "MongrelKV manifest is_oscar_rv_folded does not match model policy",
        error.HybridFingerprintMismatch => "MongrelKV model/tokenizer/adapter/prefix fingerprint mismatch",
        error.ExpiredOrNotYetValid => "MongrelKV manifest is expired or not yet valid for the current timestamp",
        error.InvalidHexDigest => "MongrelKV digest must be a valid 64-character hex SHA-256 string",
        error.InvalidBase64 => "MongrelKV inline payload is not valid base64",
        error.OutOfMemory => "Out of memory verifying MongrelKV page",
    };
}

pub fn hydrateErrorMessage(err: page_mod.HydrateError) []const u8 {
    return switch (err) {
        error.UnknownMagic => "MongrelKV page has unknown binary magic (expected MKKV, MHSP, or CHSP)",
        error.DecodeFailed => "MongrelKV binary page failed fail-closed wire decoding",
        error.NonFiniteValue => "MongrelKV page contains non-finite (NaN or Inf) tensor values",
        error.UnsupportedArchitecture => "MongrelKV page format is unsupported by the loaded model architecture",
        error.UnsupportedPosOffset => "Requested mongrel_kv_pos_offset is unsupported for this page scope or format",
        error.UnsupportedRopeRebase => "RoPE position rebasing is unsupported for local SWA, post-RoPE K-norm, or YaRN layers",
        error.GeometryMismatch => "MongrelKV page dimensions or layer geometry do not match the loaded model",
        error.HybridFingerprintMismatch => "MongrelKV hybrid envelope model/tokenizer/adapter/prefix fingerprint mismatch",
        error.ContextOverflow => "MongrelKV page plus pos_offset exceeds the model context window",
        error.ToctouMismatch => "MongrelKV staged page failed integrity re-verification",
        error.OutOfMemory => "Out of memory decoding MongrelKV page",
    };
}
