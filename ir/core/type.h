#pragma once
#include <cstdint>
#include <string>

namespace atlas::ir {

// Supported scalar element types across Tensor Core and Matrix Core targets.
enum class ScalarType : uint8_t {
    kInvalid = 0,
    kFP32,
    kFP16,
    kBF16,
    kFP8E4M3,
    kFP8E5M2,
    kINT32,
    kINT8,
    kINT4,
    kIndex,
};

// Scalar or SIMD vector value type used throughout the IR.
struct Type {
    ScalarType scalar = ScalarType::kInvalid;
    uint32_t lanes = 1;

    bool is_vector() const { return lanes > 1; }
    bool is_fp8() const { return scalar == ScalarType::kFP8E4M3 || scalar == ScalarType::kFP8E5M2; }
    bool is_floating() const {
        return scalar == ScalarType::kFP32 || scalar == ScalarType::kFP16 ||
               scalar == ScalarType::kBF16 || is_fp8();
    }

    // Returns total bitwidth of a single scalar or packed vector lane group.
    uint32_t bitwidth() const {
        uint32_t elem_bits = 0;
        switch (scalar) {
            case ScalarType::kFP32:
            case ScalarType::kINT32: elem_bits = 32; break;
            case ScalarType::kFP16:
            case ScalarType::kBF16: elem_bits = 16; break;
            case ScalarType::kFP8E4M3:
            case ScalarType::kFP8E5M2:
            case ScalarType::kINT8: elem_bits = 8; break;
            case ScalarType::kINT4: elem_bits = 4; break;
            case ScalarType::kIndex: elem_bits = 64; break;
            default: elem_bits = 0; break;
        }
        return elem_bits * lanes;
    }

    // Returns storage size in bytes rounded up for sub-byte element types.
    uint32_t byte_size() const { return (bitwidth() + 7) / 8; }

    // Formats the type in canonical IR notation (e.g., "fp16", "vec4<fp32>").
    std::string to_string() const {
        std::string base = scalar_name(scalar);
        return lanes > 1 ? ("vec" + std::to_string(lanes) + "<" + base + ">") : base;
    }

    static const char* scalar_name(ScalarType s) {
        switch (s) {
            case ScalarType::kFP32: return "fp32";
            case ScalarType::kFP16: return "fp16";
            case ScalarType::kBF16: return "bf16";
            case ScalarType::kFP8E4M3: return "fp8_e4m3";
            case ScalarType::kFP8E5M2: return "fp8_e5m2";
            case ScalarType::kINT32: return "int32";
            case ScalarType::kINT8: return "int8";
            case ScalarType::kINT4: return "int4";
            case ScalarType::kIndex: return "index";
            default: return "invalid";
        }
    }

    // Maps IR scalar types to NVIDIA CUDA C++ storage types.
    static const char* to_cuda_type(ScalarType s) {
        switch (s) {
            case ScalarType::kFP32: return "float";
            case ScalarType::kFP16: return "__half";
            case ScalarType::kBF16: return "__nv_bfloat16";
            case ScalarType::kFP8E4M3: return "__nv_fp8_e4m3";
            case ScalarType::kFP8E5M2: return "__nv_fp8_e5m2";
            case ScalarType::kINT32: return "int32_t";
            case ScalarType::kINT8: return "int8_t";
            case ScalarType::kIndex: return "int64_t";
            default: return "uint8_t";
        }
    }

    // Maps IR scalar types to AMD HIP C++ storage types.
    static const char* to_hip_type(ScalarType s) {
        switch (s) {
            case ScalarType::kFP32: return "float";
            case ScalarType::kFP16: return "__half";
            case ScalarType::kBF16: return "__hip_bfloat16";
            case ScalarType::kFP8E4M3: return "__hip_fp8_e4m3_fnuz";
            case ScalarType::kFP8E5M2: return "__hip_fp8_e5m2_fnuz";
            case ScalarType::kINT32: return "int32_t";
            case ScalarType::kINT8: return "int8_t";
            case ScalarType::kIndex: return "int64_t";
            default: return "uint8_t";
        }
    }
};

} // namespace atlas::ir
