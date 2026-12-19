"""Maps a variant name to the per-layer precision plan that produces it."""
from .quant import mixed, uniform

# Built by other scripts (they need calibration data), so 09_parity.py skips them.
EXTERNAL = {"finetuned_gptq4"}


def plan_for(name: str, n_layers: int, quality: dict) -> dict:
    """quality: variant -> row of quality.csv (mixed variants store their INT8 layers there)."""
    if name.endswith("_int8"):
        return uniform(n_layers, "int8")
    if name.endswith("_int4"):
        return uniform(n_layers, "int4")
    layers = [int(x) for x in quality[name]["int8_layers"].split()]
    return mixed(n_layers, layers)
