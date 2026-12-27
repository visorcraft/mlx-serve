# MongrelKV v1/v2 Sparse Global-Only & Hybrid State Support for `mlx-serve`

## Summary

Adds native Mindfall **MongrelKV** (`MKKV` v1/v2 sparse global-only KV pages, `MHSP` v1/v2 Qwen4 hybrid recurrent/attention state pages, and `CHSP` v1/v2 Nemotron-H / Cascade 3 hybrid Mamba-2/NoPE state pages) support directly to `mlx-serve` by consuming the canonical single-header C11 wire/security library (`mongrelkv.h`) through Zig's C translation (`b.addTranslateC`) and a minimal C11 compilation unit (`lib/mongrelkv_impl.c`) — with **zero duplicated wire codec code**.

### Key Capabilities

1. **Direct `mongrelkv.h` Integration (Zero Duplicated Wire Codec)**
   - [`lib/mongrelkv_impl.c`](lib/mongrelkv_impl.c) compiles `#define MONGRELKV_IMPLEMENTATION` once against `mongrelkv.h`.
   - [`build/libs.zig`](build/libs.zig) resolves `mongrelkv.h` via `-Dmongrelkv-include=<dir>` -> `MONGRELKV_INCLUDE_DIR` -> portable relative sibling `../mongrelkv/c`, and exposes `mongrelkv_c` via `b.addTranslateC` across macOS, Linux, and the standalone `zig build mongrelkv-test` step.
   - [`build/linux.zig`](build/linux.zig) defers the missing-`lib/mlx` error onto MLX-dependent build steps so `zig build mongrelkv-test`, `zig build preview-test`, `zig build lint`, `zig build lint-test`, and `zig build unit-closure` run cleanly on Linux hosts without staged MLX binaries.

2. **Fail-Closed `spec/SECURITY.md` Enforcement**
   - [`src/sdk/mongrelkv/security.zig`](src/sdk/mongrelkv/security.zig) implements:
     - **Opt-in disk allowlist** (`--enable-mongrel-kv-dir`, repeatable; disk loading is disabled by default and returns HTTP 400 when unconfigured).
     - **Confined POSIX I/O** via `mk_read_file_confined`: `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, component-wise symlink rejection from root to leaf, `fstat` `S_ISREG` verification (rejecting FIFOs without blocking, sockets, devices, directories), path traversal / NUL / `~` rejection, and `256 MiB` page / `4 MiB` manifest ceilings.
     - **Opt-in inline base64 payloads** (`--enable-mongrel-kv-inline`, disabled by default).
     - **Cryptographic provenance verification**: RFC 2104 HMAC-SHA256 companion manifests (`--mongrel-kv-hmac-key-file`), `.raw` sidecar `content_hash` + combined `checksum`, page CRC32 / SHA-256, `system_prompt_sha256` bound to both server policy and effective request system prompt, `vo_basis_sha256` / `base_fingerprint` + `mindfall_base_fingerprint.json` auto-discovery, strict boolean validation of `is_oscar_rv_folded` and `enable_thinking == false` (rejecting string `"false"` or truthy values), and constant-time hybrid envelope fingerprint checks (`mk_hybrid_envelope_verify_fingerprints` / `mk_ct_eq`).
     - **Multi-tenant prefix-cache isolation**: `mongrelkv:<sha256>` isolation salt folded into `Slot.cache_variant`, plus `"mongrelkv:"` -> `"standard:mongrelkv:"` spoofing escape on standard requests (`src/host/http/conn.zig`, `src/host/api/request_text.zig`).

3. **Sparse Global-Only `MKKV` v1/v2 + FP64 RoPE Rebasing + Hybrid `MHSP`/`CHSP` v1/v2**
   - [`src/sdk/mongrelkv/page.zig`](src/sdk/mongrelkv/page.zig) validates wire headers, FP16/BF16 non-finite values, strict geometry and architecture family matching (failing closed with `UnsupportedArchitecture` when a hybrid page targets a mismatched model family), FP64 RoPE key rebasing (`mk_rope_rebase_keys_f32`) with fail-closed rejection of local-SWA rebasing, post-RoPE K-norm, and YaRN, and two-phase CPU staging + worker-side TOCTOU integrity re-verification.
   - [`src/engines/mlx/mongrelkv_hydrate.zig`](src/engines/mlx/mongrelkv_hydrate.zig) and [`src/engines/mlx/prefill.zig`](src/engines/mlx/prefill.zig) implement two-phase atomic GPU hydration:
     - **Sparse global-only SWA semantics**: populates only global attention layers (`KVCache` `[1, H_kv, T, D]`), leaving local sliding-window layers unallocated (zero phantom zero-key slots or denominator dilution) while advancing `cache.step` so continuation tokens take exact global RoPE positions.
     - **Prefix prefill when `pos_offset > 0`**: prefills `[0, pos_offset)` prompt tokens before splicing rebased sparse global KV tensors.
     - **Hybrid state hydration**: writes Qwen4 GDN `conv_state` + FP32 `ssm_state`, QSA `aux_state`/`qsa_pooled`, and PLE `aux_state`/`ple_prev` (`MHSP`), and Nemotron-H / Cascade 3 Mamba-2 `conv_state` + FP32 `ssm_state` + pure-NoPE global KV (`CHSP`).
     - **Isolation & rollback safety**: [`src/engines/mlx/slot.zig`](src/engines/mlx/slot.zig), [`src/engines/mlx/batching/verdict.zig`](src/engines/mlx/batching/verdict.zig), and [`src/engines/mlx/commit.zig`](src/engines/mlx/commit.zig) set `skip_prefix_cache = true`, assign non-zero cryptographic `cache_variant`, disable PLD/drafter/MTP speculative rollback on hydrated slots, force serial exclusive decode, and block shared prefix-cache commit (`commitSlotEligible = false`).

4. **CLI & HTTP API Integration (Zero Overhead When Disabled)**
   - CLI flags in [`src/main.zig`](src/main.zig):
     - `--enable-mongrel-kv-dir <dir>` (repeatable)
     - `--mongrel-kv-hmac-key-file <path>`
     - `--mongrel-kv-system-prompt-sha256 <hex>`
     - `--mongrel-kv-base-fingerprint <hex>`
     - `--enable-mongrel-kv-inline`
   - Request fields accepted on `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, and `/v1/responses`: `mongrel_kv_page`, `mongrel_kv_page_b64`, `mongrel_kv_pos_offset`, `mongrel_kv_system_prompt_sha256`, `mongrel_kv_base_fingerprint`, `mongrel_kv_expected_crc32`, `mongrel_kv_expected_sha256`, `mongrel_kv_tenant_id`, `mongrel_kv_manifest_json`.
   - Requests without MongrelKV fields bypass all page loading/staging with zero overhead; invalid MongrelKV requests fail closed with HTTP 400 (`src/host/http/errors.zig`).

## Verification

### Executed on Linux (`x86_64`, Zig `0.17.1`, GCC & Clang)

- `zig build mongrelkv-test --summary all` — **10/10 tests passed**:
  - All 11 positive conformance fixtures (`MKKV` v1/v2, `MHSP` v1/v2, `CHSP` v1/v2)
  - All 24 negative conformance fixtures (corrupt magic/version/CRC/flags/NaN/Inf/truncated/overflow)
  - All 3 FP64 RoPE rebasing fixtures (max abs err `<= 1e-6`, bit-exact unrotated dimensions)
  - Golden HMAC-SHA256 manifest, bound provenance bundle (`mindfall_base_fingerprint.json`, `vo_basis_sha256`, `system_prompt_sha256`), all 5 negative security vectors, strict boolean enforcement, and hybrid envelope fingerprint verification
  - Confined POSIX loader tests (empty allowlist, `..`, NUL, `~`, leaf symlink, intermediate directory symlink, live `mkfifo` non-blocking rejection, size limit)
  - Prefix-cache isolation salt + `"mongrelkv:"` -> `"standard:mongrelkv:"` spoofing escape
  - Sparse global-only `MKKV` v2 hydration (`CpuReferenceCache`), empty SWA verification, RoPE rebasing, local-SWA rebase rejection, and TOCTOU tamper blocking
  - `MHSP` v2 / `CHSP` v2 architecture matching & fail-closed `UnsupportedArchitecture`
  - HTTP request validation suite (disabled allowlist, inline disabled, embedded engine, traversal, multimodal + offset, corrupt page, mismatched architecture, mismatched system prompt, `enable_thinking` rejection, valid staged request)
- `zig build preview-test --summary all` — **20/20 tests passed**
- `zig build lint -Dlint-strict=true && zig build lint-test && zig build unit-closure` — **0 enforced violations, exit 0**
- Standalone C11 ASan + UBSan bridge test (`tests/test_mongrelkv_c_bridge.c` + `lib/mongrelkv_impl.c`):
  - `gcc -std=c11 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined` — **41 checks passed, 0 failed**
  - `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined` — **41 checks passed, 0 failed**
- `zig ast-check` on all added and modified `.zig` files and `zig fmt --check` on all new Zig files — **clean**

### Not Run on This Host (macOS / Apple Silicon Metal Runtime)

- Full Metal/MLX binary link and end-to-end GPU inference (`zig build` / `zig build test` requiring macOS Apple Silicon staged `lib/mlx`) were not executed on this Linux host. All MLX FFI calls (`mlx_array_new_data`, `mlx_array_eval`, `mlx_astype`), `KVCache`/`SSMCacheEntry` field accesses, `Slot` lifecycle hooks, and `build/macos.zig` registrations were verified against the checked-in Zig sources and `zig ast-check`.
