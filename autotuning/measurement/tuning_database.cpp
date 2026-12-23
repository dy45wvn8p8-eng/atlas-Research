#include <fstream>
#include <sstream>
#include "autotuning/modeling/cost_model.h"

namespace atlas::autotuning {

TuningDatabase::TuningDatabase(std::string file_path) : file_path_(std::move(file_path)) {}

// Builds a unique composite lookup key for (target, shape, dtype, epilogue, world_size).
std::string TuningDatabase::make_key(const backends::TargetInfo& target, const ir::tensor::GemmSpec& spec) {
    std::ostringstream oss;
    oss << target.device_name << "|" << target.arch_name
        << "|" << spec.m << "x" << spec.n << "x" << spec.k
        << "|" << ir::Type::scalar_name(spec.input_dtype)
        << "|" << ir::tensor::epilogue_name(spec.epilogue)
        << "|w" << spec.world_size;
    return oss.str();
}

void TuningDatabase::upsert(const std::string& key, const TuningConfig& cfg, double latency_us, double tflops) {
    for (auto& kv : entries_) {
        if (kv.first == key) {
            kv.second = {cfg, latency_us, tflops};
            return;
        }
    }
    entries_.push_back({key, {cfg, latency_us, tflops}});
}

bool TuningDatabase::query(const std::string& key, TuningConfig& out_cfg, double* out_tflops) const {
    for (const auto& kv : entries_) {
        if (kv.first == key) {
            out_cfg = kv.second.cfg;
            if (out_tflops) *out_tflops = kv.second.tflops;
            return true;
        }
    }
    return false;
}

// Persists all tuned GEMM schedules in a portable tab-separated JSON-compatible log.
bool TuningDatabase::save() const {
    if (file_path_.empty()) return false;
    std::ofstream ofs(file_path_, std::ios::trunc);
    if (!ofs.is_open()) return false;
    for (const auto& kv : entries_) {
        const auto& c = kv.second.cfg;
        ofs << kv.first << "\t"
            << c.block_tile_m << "\t" << c.block_tile_n << "\t" << c.block_tile_k << "\t"
            << c.num_warps << "\t" << c.pipeline_stages << "\t" << c.swizzle_bits << "\t"
            << c.cluster_m << "\t" << c.cluster_n << "\t" << c.split_k << "\t"
            << (c.warp_specialized ? 1 : 0) << "\t" << (c.use_tmem ? 1 : 0) << "\t"
            << (c.use_lds_direct_load ? 1 : 0) << "\t" << (c.xcd_swizzle ? 1 : 0) << "\t"
            << kv.second.latency_us << "\t" << kv.second.tflops << "\n";
    }
    return true;
}

// Reloads persisted tuned GEMM schedules from disk.
bool TuningDatabase::load() {
    if (file_path_.empty()) return false;
    std::ifstream ifs(file_path_);
    if (!ifs.is_open()) return false;
    entries_.clear();
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string key;
        Record rec;
        int ws = 0, tmem = 0, lds = 0, xcd = 0;
        if (std::getline(iss, key, '\t') &&
            (iss >> rec.cfg.block_tile_m >> rec.cfg.block_tile_n >> rec.cfg.block_tile_k
                 >> rec.cfg.num_warps >> rec.cfg.pipeline_stages >> rec.cfg.swizzle_bits
                 >> rec.cfg.cluster_m >> rec.cfg.cluster_n >> rec.cfg.split_k
                 >> ws >> tmem >> lds >> xcd >> rec.latency_us >> rec.tflops)) {
            rec.cfg.warp_specialized = (ws != 0);
            rec.cfg.use_tmem = (tmem != 0);
            rec.cfg.use_lds_direct_load = (lds != 0);
            rec.cfg.xcd_swizzle = (xcd != 0);
            entries_.push_back({key, rec});
        }
    }
    return true;
}

size_t TuningDatabase::entry_count() const {
    return entries_.size();
}

} // namespace atlas::autotuning
