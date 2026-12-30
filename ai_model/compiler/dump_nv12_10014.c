#include <stdio.h>
#include "vsi_nn_pub.h"
#include "vnn_global.h"
#include "vnn_v2.h"
#include "vnn_pre_process.h"
/* Acuity-exported ovxlib graph (vnn_v2.c) -> native 0x00010014 NBG through TIM-VX v1.1.50 + prebuilt 6.4.11 simulator.
 * Run with VSIMULATOR_CONFIG=VIPNANODI_PID0X84 VIV_VX_ENABLE_SAVE_NETWORK_BINARY=1 VSI_USE_IMAGE_PROCESS=1.
 * The driver fills shader (SH) operations - NV12 preproc, nearest resize - into the saved NBG only when the graph is
 * executed: VerifyGraph alone leaves them as all-zero op entries (no input conversion, no upsampling on the camera).
 * So: VerifyGraph, then one RunGraph (inputs are don't-care). */
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <v2.export.data>\n", argv[0]);
        return 2;
    }
    vsi_nn_preprocess_map_element_t *pre = vnn_GetPreProcessMap();
    uint32_t pre_cnt = vnn_GetPreProcessMapCount();
    // Acuity's vnn_v2.c adds the NV12 node when VSI_NN_ENABLE_PREPROC / vnn_CreateV2 uses pre_map!
    vsi_nn_graph_t *g = vnn_CreateV2(argv[1], NULL, pre, pre_cnt, NULL, 0);
    if (!g) { printf("CreateV2 failed\n"); return 1; }
    vsi_status st = vsi_nn_VerifyGraph(g);
    printf("VerifyGraph status=%d\n", st);
    if (st == VSI_SUCCESS) {
        st = vsi_nn_RunGraph(g);
        printf("RunGraph status=%d\n", st);
    }
    vnn_ReleaseV2(g, TRUE);
    return st != VSI_SUCCESS;
}
