# Learned GEMM latency predictor with pure-Python ridge fallback and optional XGBoost backend.
from typing import Dict, List, Sequence
import math


class LearnedCostModel:
    # Encodes GEMM tile, pipeline, target hardware, and scale-out features for latency regression.
    def __init__(self, l2_reg: float = 1e-3):
        self.l2_reg = l2_reg
        self.weights: List[float] = []
        self.bias: float = 0.0
        self._xgb_model = None

    # Extracts normalized numeric feature vector from a GEMM candidate dictionary.
    @staticmethod
    def extract_features(sample: Dict[str, float]) -> List[float]:
        m = float(sample.get("m", 4096))
        n = float(sample.get("n", 4096))
        k = float(sample.get("k", 4096))
        bm = float(sample.get("block_m", 128))
        bn = float(sample.get("block_n", 128))
        bk = float(sample.get("block_k", 64))
        stages = float(sample.get("pipeline_stages", 3))
        split_k = float(sample.get("split_k", 1))
        world = float(sample.get("world_size", 1))
        peak_tflops = max(1.0, float(sample.get("peak_tflops", 989.5)))
        hbm_gbps = max(1.0, float(sample.get("hbm_gbps", 3350.0)))
        flops = 2.0 * m * n * k / max(1.0, world)
        return [
            math.log2(max(1.0, flops)),
            math.log2(max(1.0, bm * bn)),
            math.log2(max(1.0, bk)),
            stages / 6.0,
            split_k / 4.0,
            1.0 if sample.get("warp_specialized", False) else 0.0,
            1.0 if sample.get("use_tmem", False) else 0.0,
            1.0 if sample.get("xcd_swizzle", False) else 0.0,
            flops / (peak_tflops * 1e6),
            (m * k + k * n + m * n) / (hbm_gbps * 1e3),
        ]

    # Fits a linear ridge regressor via Gaussian elimination without requiring third-party packages.
    def fit(self, features: Sequence[Sequence[float]], latencies_us: Sequence[float]) -> None:
        if not features or len(features) != len(latencies_us):
            return
        d = len(features[0])
        # Build normal equations (X^T X + lambda I) w = X^T y with augmented bias column.
        aug_x = [list(row) + [1.0] for row in features]
        dim = d + 1
        ata = [[0.0] * dim for _ in range(dim)]
        aty = [0.0] * dim
        for row, y in zip(aug_x, latencies_us):
            for i in range(dim):
                aty[i] += row[i] * y
                for j in range(dim):
                    ata[i][j] += row[i] * row[j]
        for i in range(d):
            ata[i][i] += self.l2_reg

        sol = self._solve_linear(ata, aty)
        self.weights = sol[:d]
        self.bias = sol[d]

    # Predicts candidate GEMM latency in microseconds.
    def predict(self, feature_vec: Sequence[float]) -> float:
        if not self.weights:
            return 0.0
        val = self.bias + sum(w * x for w, x in zip(self.weights, feature_vec))
        return max(1e-3, val)

    @staticmethod
    def _solve_linear(a: List[List[float]], b: List[float]) -> List[float]:
        n = len(b)
        m = [row[:] + [b[i]] for i, row in enumerate(a)]
        for col in range(n):
            pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
            m[col], m[pivot] = m[pivot], m[col]
            denom = m[col][col] if abs(m[col][col]) > 1e-12 else 1e-12
            for j in range(col, n + 1):
                m[col][j] /= denom
            for r in range(n):
                if r == col:
                    continue
                factor = m[r][col]
                for j in range(col, n + 1):
                    m[r][j] -= factor * m[col][j]
        return [m[i][n] for i in range(n)]
