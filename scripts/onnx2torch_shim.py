"""Fills the gaps onnx2torch 1.5.15 has for opset-20 models: Gelu (missing entirely), newer
versions of Cast/Identity/Reshape (unchanged semantics, so aliased), and Reduce* v18+
(axes moved from an attribute to an input), and Split v18 (num_outputs instead of a split input)."""
import torch
from torch import nn
from onnx2torch.node_converters.registry import _CONVERTER_REGISTRY as REG, add_converter, OperationDescription
from onnx2torch.utils.common import OnnxToTorchModule, OperationConverterResult, OnnxMapping, onnx_mapping_from_node

for op, new, old in [("Cast", 19, 13), ("Identity", 19, 16)]:
    REG[OperationDescription(domain="", operation_type=op, version=new)] = REG[OperationDescription(domain="", operation_type=op, version=old)]

class GeluTanhExplicit(nn.Module, OnnxToTorchModule):
    """The tanh GELU formula written out in basic operations, so a converter cannot swap in its own GELU."""
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * (x * x * x))))

@add_converter(operation_type="Gelu", version=20)
def _gelu(node, graph):
    import os
    approx = node.attributes.get("approximate", "none")
    explicit = os.environ.get("GELU_EXPLICIT") == "1" and approx == "tanh"
    return OperationConverterResult(torch_module=GeluTanhExplicit() if explicit else nn.GELU(approximate=approx),
                                    onnx_mapping=onnx_mapping_from_node(node))

class Reduce(nn.Module, OnnxToTorchModule):
    def __init__(self, kind, axes, keepdims):
        super().__init__(); self.kind, self.axes, self.keepdims = kind, axes, keepdims
    def forward(self, x):
        dims = self.axes if self.axes is not None else list(range(x.dim()))
        if self.kind == "ReduceMean": return x.mean(dim=dims, keepdim=self.keepdims)
        if self.kind == "ReduceMax": return torch.amax(x, dim=dims, keepdim=self.keepdims)
        return torch.sqrt((x * x).sum(dim=dims, keepdim=self.keepdims))  # ReduceL2

def _reduce(node, graph):
    axes = None
    if len(node.input_values) > 1 and node.input_values[1]:
        axes = [int(a) for a in graph.initializers[node.input_values[1]].to_torch().tolist()]
    return OperationConverterResult(
        torch_module=Reduce(node.operation_type, axes, bool(node.attributes.get("keepdims", 1))),
        onnx_mapping=OnnxMapping(inputs=(node.input_values[0],), outputs=node.output_values))

for op, v in [("ReduceMean", 18), ("ReduceL2", 18), ("ReduceMax", 20)]:
    add_converter(operation_type=op, version=v)(_reduce)

class Reshape(nn.Module, OnnxToTorchModule):
    """Reshape v19. allowzero=1 means a 0 in the shape is a literal zero, which is what torch does anyway."""
    def __init__(self, allowzero):
        super().__init__(); self.allowzero = allowzero
    def forward(self, x, shape):
        shape = [int(s) for s in shape.tolist()]
        if not self.allowzero:
            shape = [x.shape[i] if s == 0 else s for i, s in enumerate(shape)]
        return torch.reshape(x, shape)

@add_converter(operation_type="Reshape", version=19)
def _reshape(node, graph):
    return OperationConverterResult(torch_module=Reshape(bool(node.attributes.get("allowzero", 0))),
                                    onnx_mapping=onnx_mapping_from_node(node))

class Split18(nn.Module, OnnxToTorchModule):
    """Split v18 with `num_outputs` and no `split` input (the form the openpilot 1.0 model uses): equal parts along `axis`.
    Per the ONNX spec, when the length is not divisible the last part is smaller (chunk = ceil(len / num_outputs));
    for this model every Split divides exactly, which forward() asserts so a different model cannot silently go wrong."""
    def __init__(self, axis, num_outputs):
        super().__init__(); self.axis, self.num_outputs = axis, num_outputs
    def forward(self, x):
        n = x.shape[self.axis]
        assert n % self.num_outputs == 0, (n, self.num_outputs)
        return torch.split(x, n // self.num_outputs, dim=self.axis)

@add_converter(operation_type="Split", version=18)
def _split18(node, graph):
    if len(node.input_values) > 1 and node.input_values[1]:
        raise NotImplementedError("Split v18 with a `split` input is not supported by the shim")
    num_outputs = node.attributes.get("num_outputs")
    assert num_outputs is not None and num_outputs == len(node.output_values), (num_outputs, len(node.output_values))
    return OperationConverterResult(torch_module=Split18(node.attributes.get("axis", 0), num_outputs),
                                    onnx_mapping=OnnxMapping(inputs=(node.input_values[0],), outputs=node.output_values))
