/* SPDX-License-Identifier: Apache-2.0 */
#include "campplus_sv.h"

#include <stdio.h>

int main(int argc, char **argv) {
    const char *model_dir = argc > 1 ? argv[1] : "models";
    const char *audio_a = argc > 2 ? argv[2] : "examples/assets/speaker1_a_cn_16k.wav";
    const char *audio_b = argc > 3 ? argv[3] : "examples/assets/speaker1_b_cn_16k.wav";

    campplus_sv_config_t cfg = CAMPPLUS_SV_CONFIG_INIT;
    cfg.model_dir = model_dir;

    campplus_sv_model_t *model = NULL;
    if (campplus_sv_create(&cfg, &model) != CAMPPLUS_SV_OK) {
        fprintf(stderr, "campplus_sv_create failed: %s\n", campplus_sv_last_error());
        return 1;
    }

    campplus_sv_verify_result_t res;
    if (campplus_sv_verify_file(model, audio_a, audio_b, 0.0f, &res) != CAMPPLUS_SV_OK) {
        fprintf(stderr, "campplus_sv_verify_file failed: %s\n", campplus_sv_last_error());
        campplus_sv_destroy(&model);
        return 1;
    }

    printf("score=%.4f threshold=%.2f is_same=%d\n", res.score, res.threshold, res.is_same);
    campplus_sv_destroy(&model);
    return 0;
}
