"""A small interpreter for the MIL text that make_programs.py writes (and the pieces anecore cuts from it), used to
check on Linux that the programs compute what the model computes, and to make the ladder's per-piece reference values.
It is not Core ML and not the Neural Engine: everything runs in float32 with the fp16 weights of the program.
It parses the text itself and shares no code with anecore.c.
"""
import re
import struct

import numpy as np
import torch
import torch.nn.functional as F

DTYPES = {"fp16": np.float32, "fp32": np.float32, "int32": np.int64, "uint16": np.int64, "bool": np.bool_}
TYPE_RE = r"(?:tensor<\w+, \[[^\]]*\]>|\w+)"


def parse_shape(t):
    m = re.match(r"tensor<(\w+), \[([^\]]*)\]>$", t)
    if not m:
        return t, []
    return m.group(1), [int(x) for x in m.group(2).split(",") if x.strip()]


def split_top(s):
    out, depth, cur, quote = [], 0, "", False
    for ch in s:
        if ch == '"':
            quote = not quote
        if not quote:
            if ch in "([{<":
                depth += 1
            elif ch in ")]}>":
                depth -= 1
            elif ch == "," and depth == 0:
                out.append(cur.strip())
                cur = ""
                continue
        cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def read_blob(w, off, dtype, shape):
    sent, _, size, data = struct.unpack_from("<IIQQ", w, off)
    assert sent == 0xDEADBEEF, f"no blob at {off}"
    raw = np.frombuffer(w, np.uint16 if dtype == "uint16" else np.float16, size // 2, data)
    return raw.reshape(shape).astype(DTYPES[dtype])


def const_value(text, dtype, shape, weights):
    m = re.search(r"val=" + TYPE_RE + r"\((.*)\)\]$", text)
    body = m.group(1)
    if body.startswith("BLOBFILE"):
        return read_blob(weights, int(re.search(r"offset=uint64\((\d+)\)", body).group(1)), dtype, shape)
    if dtype == "string":
        return body.strip('"')
    items = [x.strip() for x in body.strip("[]").split(",") if x.strip()]
    if dtype == "bool":
        a = np.array([x == "true" for x in items])
    else:
        a = np.array([float(x) if dtype.startswith("fp") else int(x) for x in items], DTYPES[dtype])
    return a.reshape(shape)


class Program:
    def __init__(self, text, weights):
        self.params, self.ops, self.consts, self.shapes = [], [], {}, {}
        head = re.search(r"func \w+<\w+>\((.*)\) \{\n", text)
        for p in split_top(head.group(1)):
            t, n = p.rsplit(" ", 1)
            self.params.append(n)
            self.shapes[n] = parse_shape(t)
        body = text[head.end():text.rindex("} -> (")]
        self.outputs = [x.strip() for x in text[text.rindex("} -> (") + 6:text.rindex(");")].split(",")]
        for line in body.split("\n"):
            line = line.strip()
            if not line:
                continue
            assert line.endswith(";"), line
            line = line[:-1]
            lhs, rhs = line.split(" = ", 1)
            outs = []
            for item in split_top(lhs):
                t, n = item.rsplit(" ", 1)
                self.shapes[n] = parse_shape(t)
                outs.append(n)
            m = re.match(r"(\w+)\((.*)\)(\[.*\])$", rhs)
            op, args, attrs = m.group(1), m.group(2), m.group(3)
            if op == "const":
                d, s = self.shapes[outs[0]]
                self.consts[outs[0]] = const_value(attrs, d, s, weights)
                continue
            kw = {}
            for a in split_top(args):
                k, v = a.split("=", 1)
                v = v.strip()
                kw[k.strip()] = [x.strip() for x in v[1:-1].split(",")] if v.startswith("(") else v
            self.ops.append((op, kw, outs))

    def run(self, feeds, keep=None):
        """feeds: name -> array. Returns name -> float32 array for the outputs (and every name in `keep`)."""
        env = {}
        for n in self.params:
            env[n] = torch.from_numpy(np.ascontiguousarray(feeds[n], np.float32).reshape(self.shapes[n][1]))
        keep = set(keep or ()) | set(self.outputs)
        last = {}
        for i, (_, kw, _) in enumerate(self.ops):
            for v in kw.values():
                for x in (v if isinstance(v, list) else [v]):
                    last[x] = i
        for i, (op, kw, outs) in enumerate(self.ops):
            res = self.apply(op, kw, outs, env)
            res = res if isinstance(res, (list, tuple)) else [res]
            for n, r in zip(outs, res):
                want = self.shapes[n][1]
                assert list(r.shape) == want, (op, n, list(r.shape), want)
                env[n] = r
            for v in kw.values():
                for x in (v if isinstance(v, list) else [v]):
                    if last.get(x) == i and x not in keep:
                        env.pop(x, None)
        return {n: env[n].numpy().copy() for n in keep if n in env}

    def apply(self, op, kw, outs, env):
        def v(name):
            x = kw[name]
            if x in env:
                return env[x]
            c = self.consts[x]
            return torch.from_numpy(np.ascontiguousarray(c, np.float32).reshape(c.shape).copy())

        def c(name, default=None):
            return self.consts[kw[name]] if name in kw else default

        def ints(name, default=None):
            a = c(name)
            return default if a is None else [int(z) for z in np.ravel(a)]

        x = v("x") if "x" in kw else None
        if op in ("add", "sub", "mul"):
            y = v("y")
            return x + y if op == "add" else x - y if op == "sub" else x * y
        if op == "relu":
            return F.relu(x)
        if op == "sigmoid":
            return torch.sigmoid(x)
        if op == "silu":
            return F.silu(x)
        if op == "gelu":
            return F.gelu(x, approximate="none" if c("mode") == "EXACT" else "tanh")
        if op == "rsqrt":
            return 1.0 / torch.sqrt(x + float(np.ravel(c("epsilon"))[0]))
        if op == "softmax":
            return torch.softmax(x, ints("axis")[0])
        if op in ("reduce_mean", "reduce_max"):
            dims = ints("axes")
            keepdim = bool(np.ravel(c("keep_dims"))[0])
            return x.mean(dims, keepdim=keepdim) if op == "reduce_mean" else x.amax(dims, keepdim=keepdim)
        if op == "reshape":
            return x.reshape(self.shapes[outs[0]][1])
        if op in ("expand_dims", "squeeze"):
            return x.reshape(self.shapes[outs[0]][1])
        if op == "transpose":
            return x.permute(ints("perm")).contiguous()
        if op == "slice_by_index":
            r = x.dim()
            beg, end = ints("begin"), ints("end")
            stride, bm = ints("stride", [1] * r), ints("begin_mask", [0] * r)
            em, sm = ints("end_mask", [0] * r), ints("squeeze_mask", [0] * r)
            sl = []
            for d in range(r):
                if sm[d]:
                    sl.append(beg[d])
                else:
                    sl.append(slice(None if bm[d] else beg[d], None if em[d] else end[d], stride[d]))
            return x[tuple(sl)].contiguous()
        if op == "concat":
            assert not np.ravel(c("interleave", np.array([False])))[0]
            parts = [env[n] if n in env else torch.from_numpy(np.ascontiguousarray(self.consts[n], np.float32).reshape(self.shapes[n][1]))
                     for n in kw["values"]]
            return torch.cat(parts, ints("axis")[0])
        if op == "split":
            axis = ints("axis")[0]
            sizes = ints("split_sizes") or [x.shape[axis] // ints("num_splits")[0]] * ints("num_splits")[0]
            return [t.contiguous() for t in torch.split(x, sizes, axis)]
        if op == "conv":
            w = v("weight")
            b = v("bias") if "bias" in kw else None
            pt, pad = c("pad_type"), ints("pad", [0, 0, 0, 0])
            stride, dil, groups = ints("strides"), ints("dilations"), ints("groups")[0]
            if pt == "custom":
                x = F.pad(x, (pad[2], pad[3], pad[0], pad[1]))
            else:
                assert pt == "valid", pt
            return F.conv2d(x, w, b, stride, 0, dil, groups)
        if op == "linear":
            return F.linear(x, v("weight"), v("bias") if "bias" in kw else None)
        if op == "matmul":
            y = v("y")
            if np.ravel(c("transpose_x"))[0]:
                x = x.transpose(-1, -2)
            if np.ravel(c("transpose_y"))[0]:
                y = y.transpose(-1, -2)
            return x @ y
        if op == "layer_norm":
            axes = ints("axes")
            dims = sorted(a % x.dim() for a in axes)
            mean = x.mean(dims, keepdim=True)
            var = ((x - mean) ** 2).mean(dims, keepdim=True)
            y = (x - mean) / torch.sqrt(var + float(np.ravel(c("epsilon"))[0]))
            shape = [x.shape[d] if d in dims else 1 for d in range(x.dim())]
            if "gamma" in kw:
                y = y * v("gamma").reshape(shape)
            if "beta" in kw:
                y = y + v("beta").reshape(shape)
            return y
        if op == "batch_norm":
            sh = [1, -1] + [1] * (x.dim() - 2)
            y = (x - v("mean").reshape(sh)) / torch.sqrt(v("variance").reshape(sh) + float(np.ravel(c("epsilon"))[0]))
            return y * v("gamma").reshape(sh) + v("beta").reshape(sh)
        raise NotImplementedError(op)
