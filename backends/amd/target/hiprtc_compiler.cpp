#include <cstdint>
#include <dlfcn.h>
#include <sstream>
#include <string>
#include <vector>
#include "backends/common/backend_interface.h"

namespace atlas::backends::amd {

namespace {

// Minimal HIPRTC C ABI types enabling dynamic ROCm compilation when installed.
using hiprtcProgram = void*;
using hiprtcCreateProgramFn = int (*)(hiprtcProgram*, const char*, const char*, int, const char**, const char**);
using hiprtcCompileProgramFn = int (*)(hiprtcProgram, int, const char**);
using hiprtcGetCodeSizeFn = int (*)(hiprtcProgram, size_t*);
using hiprtcGetCodeFn = int (*)(hiprtcProgram, char*);
using hiprtcDestroyProgramFn = int (*)(hiprtcProgram*);

// Wraps compiled HSACO or cross-compiled HIP source in an ATLAS binary container.
std::vector<uint8_t> pack_atlas_hsaco(const std::string& gfx_arch, const std::string& payload, bool from_hiprtc) {
    std::ostringstream hdr;
    hdr << "ATLAS_BIN_V1\n"
        << "vendor=amd\n"
        << "arch=" << gfx_arch << "\n"
        << "format=" << (from_hiprtc ? "hiprtc_hsaco" : "offline_hip_ir") << "\n"
        << "registers=256\n"
        << "shared_mem_bytes=65536\n"
        << "symbol=atlas_gemm_kernel\n"
        << "---PAYLOAD---\n"
        << payload;
    std::string blob = hdr.str();
    return std::vector<uint8_t>(blob.begin(), blob.end());
}

} // namespace

// Compiles HIP source via dynamically loaded libhiprtc when present, or emits an offline bundle.
std::vector<uint8_t> compile_hip_with_hiprtc(const std::string& hip_src, const std::string& gfx_arch) {
    const char* lib_candidates[] = {
        "libhiprtc.so",
        "/opt/rocm/lib/libhiprtc.so",
    };
    void* handle = nullptr;
    for (const char* path : lib_candidates) {
        handle = dlopen(path, RTLD_LAZY);
        if (handle) break;
    }

    if (handle) {
        auto create_prog = reinterpret_cast<hiprtcCreateProgramFn>(dlsym(handle, "hiprtcCreateProgram"));
        auto compile_prog = reinterpret_cast<hiprtcCompileProgramFn>(dlsym(handle, "hiprtcCompileProgram"));
        auto get_code_size = reinterpret_cast<hiprtcGetCodeSizeFn>(dlsym(handle, "hiprtcGetCodeSize"));
        auto get_code = reinterpret_cast<hiprtcGetCodeFn>(dlsym(handle, "hiprtcGetCode"));
        auto destroy_prog = reinterpret_cast<hiprtcDestroyProgramFn>(dlsym(handle, "hiprtcDestroyProgram"));

        if (create_prog && compile_prog && get_code_size && get_code && destroy_prog) {
            hiprtcProgram prog = nullptr;
            if (create_prog(&prog, hip_src.c_str(), "atlas_gemm.hip", 0, nullptr, nullptr) == 0) {
                std::string arch_opt = "--offload-arch=" + gfx_arch;
                const char* opts[] = {arch_opt.c_str(), "-O3"};
                if (compile_prog(prog, 2, opts) == 0) {
                    size_t code_sz = 0;
                    if (get_code_size(prog, &code_sz) == 0 && code_sz > 0) {
                        std::string code(code_sz, '\0');
                        get_code(prog, code.data());
                        destroy_prog(&prog);
                        dlclose(handle);
                        return pack_atlas_hsaco(gfx_arch, code, true);
                    }
                }
                destroy_prog(&prog);
            }
        }
        dlclose(handle);
    }

    return pack_atlas_hsaco(gfx_arch, hip_src, false);
}

} // namespace atlas::backends::amd
