"""Build the ANE-oriented variants of the lean driving model as ONNX graphs.

Usage: python -I make_variants.py [lean_fp32.onnx] [out_dir] [name,name,...]
Writes <out_dir>/<name>.onnx for every variant in VARIANTS (default models/variants/) and variants.json (interface + rewrite log).
"""
import json, os, sys
import onnx

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from gb import GB
import rewrites as R


STEPS = {
    # name -> list of (rewrite, kwargs); applied in this order
    "A":      [("A", {})],
    "A_old":  [("A", {"parts": ("gathernd", "where", "pad")})],            # the three kinds of node the 0.11.2 study replaced
    "A_neg":  [("A", {"parts": ("gather_neg",)})],                         # NEW: negative Gather index only
    "A_nopad": [("A", {"parts": ("gathernd", "where", "gather_neg")})],    # A without the zero-Gemm: shows that the constant Concat alone still stops the importer
    "B":      [("B", {})],
    "C":      [("C", {"window": False, "prune": False}), ("clean", {})],
    "C_W":    [("C", {"window": True, "prune": False}), ("clean", {})],      # NEW: desire windows as a 1x25 convolution
    "C_qk":   [("C", {"window": False, "prune": False, "qk_axis1": True}), ("clean", {})],   # NEW: QK LayerNorm over the channel axis
    "D":      [("D", {"cf": False})],
    "E":      [("Esimple", {"folds": False, "new_identities": False, "old_kinds": True}), ("tokens", {"cf": False}), ("Etok", {"prune": True})],
    "E_new":  [("Esimple", {"folds": False, "new_identities": True, "old_kinds": False})],      # NEW: identity chains of the 1.0 graph only
    "E_fold": [("Esimple", {"folds": True, "new_identities": False, "old_kinds": True}), ("tokens", {"cf": False}), ("Etok", {"prune": True})],
}
for _n, _b, _w, _q in (("ALL_DROPIN_noB", False, False, False), ("ALL_DROPIN", True, False, False), ("ALL_DROPIN_noB_W", False, True, False), ("ALL_DROPIN_noB_qk", False, False, True)):
    STEPS[_n] = [("A", {})] + ([("B", {})] if _b else []) + [("Esimple", {"folds": False, "new_identities": True, "old_kinds": True}), ("tokens", {"cf": True}),
                                                              ("C", {"window": _w, "prune": True, "qk_axis1": _q}), ("clean", {})]
for _n, _b, _w in (("ALL_noB", False, False), ("ALL", True, False), ("ALL_noB_W", False, True)):
    STEPS[_n] = [("A", {})] + ([("B", {})] if _b else []) + [("D", {"cf": True}), ("Esimple", {"folds": False, "new_identities": True, "old_kinds": True}),
                                                           ("C", {"window": _w, "prune": True}), ("clean", {})]

FUNCS = {"A": R.rw_A, "B": R.rw_B, "C": R.rw_C, "D": R.rw_D, "Esimple": R.rw_E_simple, "tokens": R.rw_tokens_shortcut, "Etok": R.rw_E_tokens, "clean": R.rw_cleanup_reshapes}


def build(name, gb):
    """Apply the rewrites of variant `name` (a GB on the lean graph). Logs the live node count after each step."""
    if name == "base":
        return gb
    for fn, kw in STEPS[name]:
        FUNCS[fn](gb, **kw)
        gb.prune()
        gb.log.append(f"  after {fn}{kw if kw else ''}: {len(gb.nodes)} nodes")
    return gb

VARIANTS = ["base", "A", "A_old", "A_neg", "A_nopad", "B", "C", "C_W", "C_qk", "D", "E", "E_new", "E_fold", "ALL_DROPIN_noB", "ALL_DROPIN", "ALL_DROPIN_noB_W", "ALL_DROPIN_noB_qk", "ALL_noB", "ALL", "ALL_noB_W"]    # base = the lean model, copied unchanged


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "models", "driving_supercombo_lean_fp32.onnx")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "models", "variants")
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else VARIANTS
    os.makedirs(out, exist_ok=True)
    model = onnx.load(src)
    meta = {}
    import layout as LAYOUT
    lay = LAYOUT.describe(model)
    print("layout derived from the lean model:", lay)
    for name in only:
        if name == "base":
            import shutil
            shutil.copyfile(src, os.path.join(out, "base.onnx"))
            m = model
            meta["base"] = {"nodes": len(m.graph.node), "ops": {}, "log": ["unchanged copy of the lean model"], "layout": lay,
                            "inputs": [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input],
                            "outputs": [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]}
            print(f"base: copy of {src}")
            continue
        gb = build(name, GB(model))
        m = gb.finalize()
        path = os.path.join(out, f"{name}.onnx")
        onnx.save(m, path)
        ops = {}
        for n in m.graph.node:
            ops[n.op_type] = ops.get(n.op_type, 0) + 1
        meta[name] = {"nodes": len(m.graph.node), "ops": ops, "log": gb.log, "layout": lay,
                      "inputs": [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input],
                      "outputs": [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]}
        print(f"{name}: {len(m.graph.node)} ONNX nodes -> {path}")
    j = os.path.join(out, "variants.json")
    old = json.load(open(j)) if os.path.exists(j) else {}
    old.update(meta)
    json.dump(old, open(j, "w"), indent=1)

if __name__ == "__main__":
    main()
