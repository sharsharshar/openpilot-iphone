"""Checks the committed programs (ios/ANEPrograms) and the C code that handles them against milsim.py:
    python -I check_programs.py <anetool> [program ...]        (needs numpy and torch)

For each program: the weight file built by anecore from the shipped package; every program against the float32
reference over a few steps; the ladder's pieces, cut by anecore and run one after the other, against the whole
program; the rank-4 wrapper; every operation anecore can run on the CPU against milsim on the same random inputs;
and the reference values in golden.bin.
"""
import json, os, subprocess, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.dirname(HERE))
import milsim
import make_programs as M

PROG = os.path.join(ROOT, "ios", "ANEPrograms")
BASE_W = os.path.join(ROOT, "coreml", "driving_supercombo.mlpackage", "Data", "com.apple.CoreML", "weights", "weight.bin")
STEPS = 4


def main():
    tool, only = os.path.abspath(sys.argv[1]), sys.argv[2:]
    man = json.load(open(os.path.join(PROG, "manifest.json")))
    ref = M.load_reference()
    golden = np.fromfile(os.path.join(PROG, "golden.bin"), "<f4")
    gstate = np.fromfile(os.path.join(PROG, "golden_state.bin"), "<f2").astype(np.float32)
    failures = 0

    def check(ok, text):
        nonlocal failures
        failures += not ok
        print(("ok   " if ok else "FAIL ") + text, flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        def t(*a):
            subprocess.run([tool] + list(a), check=True)

        for p in man["programs"]:
            name = p["name"]
            if only and name not in only:
                continue
            mil = os.path.join(PROG, p["mil"])
            wpath = os.path.join(tmp, name + ".weight.bin")
            t("weights", os.path.join(PROG, p["recipe"]), BASE_W, os.path.join(PROG, "extra.bin"), wpath)
            weights = open(wpath, "rb").read()
            check(len(weights) == p["weight_bytes"], f"{name}: weight file built, {len(weights)} bytes")
            prog = milsim.Program(open(mil).read(), weights)

            outs, _ = M.run_steps(prog, ref, STEPS)
            d = np.abs(outs - ref["outputs"][:STEPS])
            check(d.mean() < 0.02 and d.max() < 3.0, f"{name}: {STEPS} steps vs float32 reference, max {d.max():.3f} mean {d.mean():.5f}")

            feeds = M.step_feeds(ref, 1, M.zero_state())
            whole = prog.run(feeds)
            env = {k: np.asarray(v, np.float32) for k, v in feeds.items()}
            start = 0
            for c in p["cuts"]:
                piece = os.path.join(tmp, "piece.mil")
                t("cut", mil, str(start), str(c["end"]), piece)
                pp = milsim.Program(open(piece).read(), weights)
                env.update(pp.run({n: env[n] for n in pp.params}))
                start = c["end"]
            same = all(np.array_equal(env[n], whole[n]) for n in whole)
            check(same, f"{name}: {len(p['cuts'])} pieces in sequence give the whole program's outputs exactly")

            r4 = os.path.join(tmp, "r4.mil")
            t("rank4", mil, r4)
            q = milsim.Program(open(r4).read(), weights)
            shapes = {n: q.shapes[n][1] for n in q.params}
            got = q.run({n: np.asarray(feeds[n.replace("__r4", "")], np.float32).reshape(shapes[n]) for n in q.params})
            same = all(np.array_equal(got[n].ravel(), whole[n.replace("__r4", "")].ravel()) for n in got)
            check(same, f"{name}: rank-4 wrapper gives the same outputs")

            # golden values, as the app will compare them
            state = M.run_steps(prog, ref, man["golden_step"])[1]
            sizes = [g["count"] for g in man["golden_inputs"]]
            want = {g["name"]: gstate[g["offset"]:g["offset"] + g["count"]] for g in man["golden_inputs"]}
            for k in state:
                d = np.abs(state[k].astype(np.float16).astype(np.float32).ravel() - want[k]).max()
                check(d < 1.0, f"{name}: golden input {k} is this program's state after {man['golden_step']} steps (max diff {d:.3f}, {sum(sizes)} values)")
            desire = np.zeros(8, np.float32)
            desire[man["golden_desire"]] = 1
            gf = M.step_feeds(ref, man["golden_step"], {k: want[k].reshape(M.zero_state()[k].shape) for k in want}, desire)
            names = [v["name"] for c in p["cuts"] for v in c["values"]]
            vals = prog.run(gf, keep=names)
            worst = 0.0
            for c in p["cuts"]:
                for v in c["values"]:
                    flat = vals[v["name"]].ravel()
                    assert flat.size == v["elements"]
                    sm = flat[::v["stride"]][:v["count"]]
                    g = golden[v["offset"]:v["offset"] + v["count"]]
                    worst = max(worst, float(np.abs(sm - g).max() / max(1.0, np.abs(g).max())))
            check(worst < 0.02, f"{name}: golden values reproduce (worst difference relative to the tensor's largest value {worst:.5f})")

            # CPU operations against the interpreter, on random inputs
            listing = subprocess.run([tool, "ops", mil], check=True, capture_output=True, text=True).stdout.split("\n")
            cpu = [int(x.split()[0]) for x in listing if x and x.split()[2] == "1"]
            rng = np.random.default_rng(1)
            d = os.path.join(tmp, "host_" + name)
            os.makedirs(d)
            expect = {}
            for k in cpu:
                op, kw, onames = prog.ops[k]
                used = []
                for key, v in kw.items():
                    for x in (v if isinstance(v, list) else [v]):
                        if x not in prog.consts:
                            used.append(x)
                import torch
                env = {}
                for i, x in enumerate(used):
                    shape = prog.shapes[x][1]
                    arr = rng.standard_normal(int(np.prod(shape))).astype(np.float32)
                    if x not in env:
                        env[x] = torch.from_numpy(arr.reshape(shape))
                for i, x in enumerate(used):
                    env[x].numpy().tofile(os.path.join(d, f"{k}.in{i}"))
                res = prog.apply(op, kw, onames, env)
                expect[k] = [r.numpy().copy() for r in (res if isinstance(res, (list, tuple)) else [res])]
            t("host", mil, wpath, d)
            worst, worst_op, kinds = 0.0, "", set()
            for k in cpu:
                kinds.add(prog.ops[k][0])
                for i, e in enumerate(expect[k]):
                    g = np.fromfile(os.path.join(d, f"{k}.out{i}"), np.float32)
                    w = e.ravel()
                    fin = np.isfinite(w)     # the shipped graph adds -inf in its attention mask: those must match exactly
                    if not np.array_equal(g[~fin], w[~fin], equal_nan=True) or not np.isfinite(g[fin]).all():
                        diff = float("inf")
                    else:
                        diff = float(np.abs(g[fin] - w[fin]).max() / max(1.0, np.abs(w[fin]).max())) if fin.any() else 0.0
                    if diff > worst:
                        worst, worst_op = diff, f"{k} {prog.ops[k][0]}"
            check(bool(worst < 1e-4), f"{name}: {len(cpu)} CPU operations ({', '.join(sorted(kinds))}) match the interpreter, "
                                f"worst {worst:.2e} {worst_op}")
    print(f"check_programs: {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
