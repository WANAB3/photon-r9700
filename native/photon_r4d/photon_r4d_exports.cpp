/* photon_r4d_exports.cpp -- Radiance 2.5 RAD_PLUGIN_KERNEL export block for PHOTON-R4D. */
#include "photon_r4d.h"
#include "rad_abi_layout.h"

#include <dirent.h>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "photon_r4d",
    "1.0.0",
    "In-engine KV-layer 2-tier semigroup PHOTON (PHOTON-R4D) for AMD RDNA4 (gfx1201): "
    "photon_kv_update + photon_attn_decode over bf16/i8/i4r paged KV caches",
    "gfx1201",
};

RadKernelInfo make_ref_row(int op_idx, RadLaunchFn launch, const char* name) {
    RadKernelInfo x = photon_r4d_row(op_idx, launch, nullptr);
    x.name = name;
    x.domain = RAD_DOMAIN_HOST;
    x.priority = 0;
    return x;
}

int check_gfx12_topology(const char* root) {
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    bool card = false, gfx12 = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2) {
            if (std::strcmp(key, "gfx_target_version") || v == 0) continue;
            card = true;
            if (v >= 120000ull && v < 130000ull) gfx12 = true;
        }
        std::fclose(f);
    }
    closedir(d);
    return (card && !gfx12) ? RAD_E_UNSUPPORTED : RAD_OK;
}

} /* namespace */

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_reference(void) { return 0; }

extern "C" int rad_plugin_open(void) {
    return check_gfx12_topology("/sys/class/kfd/kfd/topology/nodes");
}

extern "C" int rad_kernel_reference(int i) {
#ifdef PHOTON_R4D_WITH_DEVICE
    return (i >= 0 && i < PHOTON_N_DEV) ? 0 : 1;
#else
    (void)i;
    return 1;
#endif
}

extern "C" int rad_kernel_schema_count(void) { return photon_r4d_schema_count(); }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return photon_r4d_schema_at(i); }

extern "C" int rad_kernel_count(void) {
#ifdef PHOTON_R4D_WITH_DEVICE
    return PHOTON_N_DEV + PHOTON_N_REF;
#else
    return PHOTON_N_REF;
#endif
}

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
#ifdef PHOTON_R4D_WITH_DEVICE
    static const RadKernelInfo dev[PHOTON_N_DEV] = {
        photon_r4d_row(0, photon_dev_kv_update, nullptr),
        photon_r4d_row(1, photon_dev_attn_decode, photon_dev_attn_scratch),
    };
    if (i >= 0 && i < PHOTON_N_DEV) return &dev[i];
    i -= PHOTON_N_DEV;
#endif
    static const RadKernelInfo ref[PHOTON_N_REF] = {
        make_ref_row(0, photon_ref_kv_update,   "photon_r4d_kv_update_ref"),
        make_ref_row(1, photon_ref_attn_decode, "photon_r4d_attn_decode_ref"),
    };
    return (i >= 0 && i < PHOTON_N_REF) ? &ref[i] : nullptr;
}
