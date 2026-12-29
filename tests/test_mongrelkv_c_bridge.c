/*
 * Standalone strict C11 ASan + UBSan verification of mlx-serve's MongrelKV bridge
 * (`lib/mongrelkv_impl.c` consuming canonical `mongrelkv.h`, zero duplicated codec).
 *
 * Build & run (GCC & Clang):
 *   cc -std=c11 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined \
 *      -I../mongrelkv/c tests/test_mongrelkv_c_bridge.c lib/mongrelkv_impl.c -lm \
 *      -o /tmp/test_mlx_serve_mk_c && /tmp/test_mlx_serve_mk_c ../mongrelkv/conformance
 */

#define _XOPEN_SOURCE 700
#include "mongrelkv.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_checks = 0;
static int g_failed = 0;

#define EXPECT(cond, msg)                                                       \
    do {                                                                        \
        g_checks++;                                                             \
        if (!(cond)) {                                                          \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));   \
            g_failed++;                                                         \
        }                                                                       \
    } while (0)

static uint8_t *read_all_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    buf[sz] = 0u;
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

static void sha256_update_f32_le(mk_sha256_ctx_t *ctx, const float *vals, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        uint32_t bits = 0u;
        uint8_t le[4];
        memcpy(&bits, &vals[i], 4u);
        le[0] = (uint8_t)(bits & 0xFFu);
        le[1] = (uint8_t)((bits >> 8u) & 0xFFu);
        le[2] = (uint8_t)((bits >> 16u) & 0xFFu);
        le[3] = (uint8_t)((bits >> 24u) & 0xFFu);
        mk_sha256_update(ctx, le, 4u);
    }
}

static void test_mkkv_v2_and_rope(const char *conf_dir) {
    char path[1024];
    uint8_t *buf = NULL;
    size_t len = 0u;
    mk_mkkv_page_t page;
    mk_status_t st;
    mk_sha256_ctx_t hctx;
    uint8_t dig[32];
    char hex[65];
    size_t li;

    snprintf(path, sizeof(path), "%s/positive/mkkv_v2_mixed_l23q8_restq4.mkkv", conf_dir);
    buf = read_all_file(path, &len);
    EXPECT(buf != NULL, "read mkkv_v2_mixed_l23q8_restq4.mkkv");
    if (buf == NULL) return;

    EXPECT(len == 22644u, "mkkv v2 exact wire length");
    EXPECT(mk_crc32(buf, len) == 1280629799u, "mkkv v2 exact CRC32");

    st = mk_mkkv_parse(buf, len, 1, &page);
    EXPECT(st == MK_OK, "mk_mkkv_parse succeeds on v2 mixed");
    if (st == MK_OK) {
        EXPECT(page.version == 2u, "version == 2");
        EXPECT(page.n_layers == 4u, "4 global layers");
        EXPECT(page.n_tokens == 4u, "4 tokens");
        mk_sha256_init(&hctx);
        for (li = 0u; li < page.n_layers; ++li) {
            size_t elems = (size_t)page.n_tokens * (size_t)page.n_kv_heads * (size_t)page.layers[li].head_dim;
            float *kf = (float *)malloc(elems * sizeof(float));
            float *vf = (float *)malloc(elems * sizeof(float));
            EXPECT(kf != NULL && vf != NULL, "alloc K/V buffers");
            if (kf != NULL && vf != NULL) {
                EXPECT(mk_mkkv_dequantize_layer(&page, li, kf, vf, elems) == MK_OK, "dequantize layer");
                sha256_update_f32_le(&hctx, kf, elems);
                sha256_update_f32_le(&hctx, vf, elems);
                {
                    mk_rope_params_t rp = { MK_ROPE_PROPORTIONAL, page.layers[li].head_dim, 128u, 1000000.0, 1.0, 0, 0.0, NULL, 0u };
                    EXPECT(mk_rope_rebase_keys_f32_checked(kf, elems, (size_t)page.n_tokens * (size_t)page.n_kv_heads, 64, &rp) == MK_OK,
                           "FP64 proportional RoPE rebase");
                    rp.has_k_norm_after_rope = 1;
                    EXPECT(mk_rope_rebase_keys_f32_checked(kf, elems, (size_t)page.n_tokens * (size_t)page.n_kv_heads, 64, &rp) == MK_ERR_UNSUPPORTED,
                           "post-RoPE K-norm fails closed");
                }
            }
            free(kf);
            free(vf);
        }
        mk_sha256_final(&hctx, dig);
        mk_hex_encode(dig, 32u, hex);
        EXPECT(strcmp(hex, "6f893fc8f01c75b488d5d76a77c773e2e039218f7994a177664bd1a7492c1a85") == 0,
               "mkkv v2 dequant FP32 SHA-256 matches golden vector");
        mk_mkkv_page_free(&page);
    }
    free(buf);
}

static void test_hybrid_mhsp_and_chsp(const char *conf_dir) {
    char path[1024];
    uint8_t *buf = NULL;
    size_t len = 0u;
    mk_mhsp_page_t mhsp;
    mk_chsp_page_t chsp;

    snprintf(path, sizeof(path), "%s/positive/mhsp_v2_int8_g32.mhsp", conf_dir);
    buf = read_all_file(path, &len);
    EXPECT(buf != NULL && len == 9492u, "read mhsp_v2_int8_g32.mhsp");
    if (buf != NULL) {
        EXPECT(mk_mhsp_decode(buf, len, &mhsp) == MK_OK, "decode mhsp v2");
        EXPECT(mhsp.envelope.version == 2u && mhsp.header.n_gdn == 1u && mhsp.header.n_qsa == 1u, "mhsp geometry");
        {
            uint8_t *re_enc = NULL;
            size_t re_len = 0u;
            EXPECT(mk_mhsp_encode(&mhsp, MK_RECURRENT_INT8_G32, &re_enc, &re_len) == MK_OK, "re-encode mhsp v2 rec8");
            EXPECT(re_enc != NULL && re_len == len && memcmp(re_enc, buf, len) == 0, "mhsp v2 rec8 byte-exact roundtrip");
            mk_free(re_enc);
        }
        mk_mhsp_page_free(&mhsp);
        free(buf);
    }

    snprintf(path, sizeof(path), "%s/positive/chsp_v2_int8_g32.chsp", conf_dir);
    buf = read_all_file(path, &len);
    EXPECT(buf != NULL && len == 6686u, "read chsp_v2_int8_g32.chsp");
    if (buf != NULL) {
        EXPECT(mk_chsp_decode(buf, len, &chsp) == MK_OK, "decode chsp v2");
        EXPECT(chsp.envelope.version == 2u && chsp.header.rope_dim == 0u && chsp.n_mamba_layers == 2u, "chsp pure-NoPE geometry");
        {
            uint8_t *re_enc = NULL;
            size_t re_len = 0u;
            EXPECT(mk_chsp_encode(&chsp, MK_RECURRENT_INT8_G32, &re_enc, &re_len) == MK_OK, "re-encode chsp v2 rec8");
            EXPECT(re_enc != NULL && re_len == len && memcmp(re_enc, buf, len) == 0, "chsp v2 rec8 byte-exact roundtrip");
            mk_free(re_enc);
        }
        mk_chsp_page_free(&chsp);
        free(buf);
    }
}

static void test_security_and_confined_io(const char *conf_dir) {
    char sec_dir[1024];
    uint8_t *manifest = NULL;
    size_t mlen = 0u;
    uint8_t comb[32];
    char hex[65];

    snprintf(sec_dir, sizeof(sec_dir), "%s/security", conf_dir);
    EXPECT(mk_read_file_confined(sec_dir, "golden_manifest.json", 4096u, &manifest, &mlen) == MK_OK,
           "confined read golden_manifest.json");
    if (manifest != NULL) {
        const char *good_key = "mindfall-hmac-golden-key";
        const char *bad_key = "wrong-hmac-key";
        EXPECT(mk_verify_manifest_json_hmac(manifest, mlen, (const uint8_t *)good_key, strlen(good_key)) == MK_OK,
               "golden HMAC passes");
        EXPECT(mk_verify_manifest_json_hmac(manifest, mlen, (const uint8_t *)bad_key, strlen(bad_key)) == MK_ERR_HMAC_MISMATCH,
               "wrong HMAC fails closed");
        mk_free(manifest);
    }

    {
        mk_confined_bundle_t bundle;
        EXPECT(mk_read_confined_bundle(sec_dir, "bound_page.mkkv", MK_MAX_PAGE_BYTES, &bundle) == MK_OK,
               "single-dirfd confined bundle read");
        EXPECT(bundle.has_manifest != 0 && bundle.has_raw != 0 && bundle.page_len > 0u, "bundle has page+manifest+raw");
        if (bundle.has_raw && bundle.page_bytes != NULL) {
            EXPECT(mk_combined_page_checksum(bundle.raw_bytes, bundle.raw_len, bundle.page_bytes, bundle.page_len, comb) == MK_OK,
                   "combined checksum from confined bundle");
            mk_hex_encode(comb, 32u, hex);
            EXPECT(strcmp(hex, "29aac4de40fbda3b82bb86b5e0cd544b26865f2ecad771021ba2e25345b95c3c") == 0,
                   "combined checksum matches bound_page.manifest.json");
        }
        mk_confined_bundle_free(&bundle);
    }

    /* Path traversal fails closed */
    EXPECT(mk_read_file_confined(sec_dir, "../vectors.json", 4096u, &manifest, &mlen) == MK_ERR_SECURITY,
           "traversal fails closed");
    EXPECT(mk_read_file_confined(sec_dir, "/etc/passwd", 4096u, &manifest, &mlen) == MK_ERR_SECURITY,
           "escape fails closed");

    /* Negative fixture fails closed */
    {
        char neg_dir[1024];
        uint8_t *nbuf = NULL;
        size_t nlen = 0u;
        mk_chsp_page_t chsp;
        snprintf(neg_dir, sizeof(neg_dir), "%s/negative", conf_dir);
        EXPECT(mk_read_file_confined(neg_dir, "chsp_f32_kv_rejected.chsp", MK_MAX_PAGE_BYTES, &nbuf, &nlen) == MK_OK,
               "read chsp_f32_kv_rejected.chsp");
        if (nbuf != NULL) {
            EXPECT(mk_chsp_decode(nbuf, nlen, &chsp) != MK_OK, "CHSP kv_type=F32 rejected");
            mk_free(nbuf);
        }
    }
}

int main(int argc, char **argv) {
    const char *conf_dir = (argc > 1) ? argv[1] : "../mongrelkv/conformance";
    test_mkkv_v2_and_rope(conf_dir);
    test_hybrid_mhsp_and_chsp(conf_dir);
    test_security_and_confined_io(conf_dir);
    printf("mlx-serve C11 MongrelKV bridge: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
