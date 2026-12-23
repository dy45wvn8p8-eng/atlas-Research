# Computes and renders Roofline summaries for H100, H200, B200, CDNA2, and CDNA3 GEMM runs.
from typing import Dict, List


# Formats an ASCII Roofline comparison table and optionally saves a matplotlib chart.
def plot_roofline(points: List[Dict[str, object]], output_png: str = "") -> str:
    header = f"{'Target':<8} {'Arch':<8} {'Tile':<12} {'TFLOPS':>10} {'Latency(us)':>12} {'TC Util%':>9}"
    lines = [header, "-" * len(header)]
    for p in points:
        lines.append(
            f"{str(p.get('target', '')):<8} "
            f"{str(p.get('arch', '')):<8} "
            f"{str(p.get('tile', '')):<12} "
            f"{float(p.get('tflops', 0.0)):>10.2f} "
            f"{float(p.get('total_us', 0.0)):>12.2f} "
            f"{float(p.get('tc_util_pct', 0.0)):>9.1f}"
        )
    summary = "\n".join(lines)
    if output_png:
        try:
            import matplotlib.pyplot as plt
            labels = [f"{p['target']}({p['world_size']}x)" for p in points]
            vals = [float(p.get("tflops", 0.0)) for p in points]
            plt.figure(figsize=(10, 4))
            plt.bar(labels, vals)
            plt.ylabel("Achieved TFLOPS")
            plt.title("ATLAS GEMM Roofline Across H100 / H200 / B200 / CDNA2 / CDNA3")
            plt.tight_layout()
            plt.savefig(output_png)
        except ImportError:
            pass
    return summary
