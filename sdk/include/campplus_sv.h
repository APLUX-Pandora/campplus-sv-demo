/* SPDX-License-Identifier: Apache-2.0 */
#ifndef CAMPPLUS_SV_H
#define CAMPPLUS_SV_H

#include <stddef.h>
#include <stdint.h>

#include "pandora_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define CAMPPLUS_SV_API __declspec(dllexport)
#else
#define CAMPPLUS_SV_API __attribute__((visibility("default")))
#endif

#define CAMPPLUS_SV_ABI_VERSION 1

#define CAMPPLUS_SV_VERSION_MAJOR 1
#define CAMPPLUS_SV_VERSION_MINOR 0
#define CAMPPLUS_SV_VERSION_PATCH 0
#define CAMPPLUS_SV_VERSION_STRING "1.0.0"

typedef struct campplus_sv_model campplus_sv_model_t;

enum {
    CAMPPLUS_SV_OK                =  0,
    CAMPPLUS_SV_ERROR_ARGUMENT    = -1, /* null ptr, duration < min, invalid sr, small buffer */
    CAMPPLUS_SV_ERROR_IO          = -2, /* missing file, size mismatch, decode failure */
    CAMPPLUS_SV_ERROR_BACKEND     = -3, /* aidem decrypt failure or ORT inference failure */
    CAMPPLUS_SV_ERROR_STATE       = -4, /* invalid or closed handle state */
    CAMPPLUS_SV_ERROR_INTERNAL    = -5, /* other internal failure */
    CAMPPLUS_SV_ERROR_UNSUPPORTED = -6, /* valid runtime option unsupported by this SDK */
};

typedef struct {
    uint32_t                 struct_size;       /* sizeof(campplus_sv_config_t) */
    uint32_t                 abi_version;       /* CAMPPLUS_SV_ABI_VERSION */
    const char              *model_dir;         /* model directory containing models.json or config.json */
    const pandora_runtime_t *runtime;           /* optional; NULL uses default Runtime */
    float                    default_threshold; /* <=0 -> manifest/config default (0.33) */
    float                    min_duration_sec;  /* <=0 -> manifest/config default (0.3s); no upper limit */
    uint32_t                 reserved[4];
} campplus_sv_config_t;

#define CAMPPLUS_SV_CONFIG_INIT \
    { sizeof(campplus_sv_config_t), CAMPPLUS_SV_ABI_VERSION, NULL, NULL, 0.0f, 0.0f, {0, 0, 0, 0} }

typedef struct {
    uint32_t struct_size;
    uint32_t embedding_dim;     /* 192 */
    uint32_t sample_rate;       /* 16000 */
    float    default_threshold; /* 0.33 */
    float    min_duration_sec;  /* 0.3 */
    char     model_name[64];
} campplus_sv_info_t;

typedef struct {
    float   score;     /* cosine similarity [-1.0, 1.0] */
    float   threshold; /* threshold used for decision */
    int32_t is_same;   /* 1 = same speaker, 0 = different speaker */
} campplus_sv_verify_result_t;

/* Version, error reporting & lifecycle */
CAMPPLUS_SV_API const char *campplus_sv_version(void);
CAMPPLUS_SV_API const char *campplus_sv_last_error(void);
CAMPPLUS_SV_API int campplus_sv_create(const campplus_sv_config_t *cfg, campplus_sv_model_t **out_model);
CAMPPLUS_SV_API int campplus_sv_destroy(campplus_sv_model_t **model);
CAMPPLUS_SV_API int campplus_sv_get_info(const campplus_sv_model_t *model, campplus_sv_info_t *out_info);

/* Embedding extraction: normalize != 0 outputs L2 unit vector; emb_capacity >= embedding_dim (192) */
CAMPPLUS_SV_API int campplus_sv_embed_file(
    campplus_sv_model_t *model,
    const char *audio_path,
    int32_t normalize,
    float *out_emb,
    uint32_t emb_capacity);

CAMPPLUS_SV_API int campplus_sv_embed_bytes(
    campplus_sv_model_t *model,
    const void *data,
    size_t size,
    int32_t normalize,
    float *out_emb,
    uint32_t emb_capacity);

CAMPPLUS_SV_API int campplus_sv_embed_pcm(
    campplus_sv_model_t *model,
    const float *pcm,
    size_t num_samples,
    int32_t sample_rate,
    int32_t normalize,
    float *out_emb,
    uint32_t emb_capacity);

/* 1:1 verification: threshold <= 0.0f uses model default_threshold */
CAMPPLUS_SV_API int campplus_sv_verify_file(
    campplus_sv_model_t *model,
    const char *path_a,
    const char *path_b,
    float threshold,
    campplus_sv_verify_result_t *out_result);

CAMPPLUS_SV_API int campplus_sv_verify_pcm(
    campplus_sv_model_t *model,
    const float *pcm_a, size_t len_a, int32_t sr_a,
    const float *pcm_b, size_t len_b, int32_t sr_b,
    float threshold,
    campplus_sv_verify_result_t *out_result);

/* Pure cosine similarity */
CAMPPLUS_SV_API int campplus_sv_cosine_similarity(
    const float *emb_a,
    const float *emb_b,
    uint32_t dim,
    float *out_score);

#ifdef __cplusplus
}
#endif

#endif /* CAMPPLUS_SV_H */
