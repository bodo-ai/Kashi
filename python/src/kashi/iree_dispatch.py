"""Shared metadata and dispatch setup for IREE's direct kernel launchers.

The Flow phase describes logical arguments, Stream lowering describes the
physical binding and constant ABI, and ExecutableTargets describes the launch.
Each backend supplies its own executable image loader and launch function.
"""

import contextlib
import ctypes
import json
import operator
import re
from itertools import islice
from math import prod

import torch

_SSA = r"%[A-Za-z0-9_.$-]+(?:#[0-9]+)?"

# IREE lowers signed and unsigned Torch integers to signless tensor elements;
# the generated instructions still preserve the source operation's semantics.
_FLOW_DTYPES = {
    "f64": (torch.float64,),
    "f32": (torch.float32,),
    "f16": (torch.float16,),
    "bf16": (torch.bfloat16,),
    "i1": (torch.bool,),
    "i8": (torch.int8, torch.uint8),
    "ui8": (torch.uint8,),
    "i16": (torch.int16, torch.uint16),
    "ui16": (torch.uint16,),
    "i32": (torch.int32, torch.uint32),
    "ui32": (torch.uint32,),
    "i64": (torch.int64, torch.uint64),
    "ui64": (torch.uint64,),
}


def _unsupported(export, what):
    """Report an ABI construct together with its executable export."""
    raise NotImplementedError(f"IREE GPU export {export}: unsupported {what}")


def _balanced(text, start, opening, closing):
    """Return the contents and end position of a balanced textual IR group."""
    depth = 0
    quoted = False
    escaped = False
    for pos in range(start, len(text)):
        char = text[pos]
        if quoted:
            if char == '"' and not escaped:
                quoted = False
            escaped = char == "\\" and not escaped
            continue
        if char == '"':
            quoted = True
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if not depth:
                return text[start + 1 : pos], pos + 1
    raise ValueError(f"Unterminated {opening} group in IREE metadata")


def _split(text):
    """Split comma-separated MLIR values without splitting nested types."""
    parts, start, stack = [], 0, []
    pairs = {">": "<", ")": "(", "]": "[", "}": "{"}
    for i, char in enumerate(text):
        if char in "<([{":
            stack.append(char)
        elif char in ">)]}" and stack and stack[-1] == pairs[char]:
            stack.pop()
        elif char == "," and not stack:
            parts.append(text[start:i].strip())
            start = i + 1
    if text[start:].strip():
        parts.append(text[start:].strip())
    return parts


def _alignment(attributes, name, export):
    """Read optional byte alignment; default to one byte when the attribute is absent.

    ``name`` selects the Stream/HAL attribute in ``attributes``. Require one
    positive power-of-two value and reject malformed or duplicate declarations
    with ``export`` in the diagnostic. This is an address constraint, not an
    element count or a guarantee supplied by merely reading the metadata.
    """
    matches = [attr for attr in _split(attributes) if re.match(rf"{name}\b", attr)]
    if not matches:
        return 1
    if len(matches) != 1:
        _unsupported(export, f"duplicate {name} attributes")
    match = re.fullmatch(
        rf"{name}\s*=\s*(\d+)\s*:\s*i(?:32|64)|{name}\s*=\s*(\d+)\s*:\s*index",
        matches[0],
    )
    if not match:
        _unsupported(export, f"{name} attribute {matches[0]}")
    alignment = int(next(value for value in match.groups() if value is not None))
    if not alignment or alignment & (alignment - 1):
        _unsupported(export, f"{name} alignment {alignment}")
    return alignment


def _phase(directory, suffix):
    """Find the unique requested compilation phase, never guessing a match."""
    paths = list((directory / "phases").glob(f"*.{suffix}.mlir"))
    if len(paths) != 1:
        raise RuntimeError(
            f"Expected one IREE {suffix} phase in {directory}, found {len(paths)}"
        )
    return paths[0].read_text()


def _executable(text, kind, name):
    """Extract the named executable, including its nested bodies."""
    pattern = rf"\b{re.escape(kind)}\.executable\s+(?:private|public)\s+@{re.escape(name)}(?=\s|\{{)"
    match = re.search(pattern, text)
    if not match:
        raise RuntimeError(f"Missing {kind}.executable @{name}")
    start = text.find("{", match.end())
    if start < 0:
        raise RuntimeError(f"Missing body for {kind}.executable @{name}")
    return _balanced(text, start, "{", "}")[0]


def _function(text, export):
    """Extract an export's function arguments and body from flow or stream IR."""
    match = re.search(
        rf"\bfunc\.func\s+(?:(?:private|public)\s+)?@{re.escape(export)}\s*\(", text
    )
    if not match:
        raise RuntimeError(f"Missing function for IREE GPU export {export}")
    args, end = _balanced(text, match.end() - 1, "(", ")")
    body_start = text.find("{", end)
    if body_start < 0:
        raise RuntimeError(f"Missing function body for IREE GPU export {export}")
    body, _ = _balanced(text, body_start, "{", "}")
    return _split(args), body


def _flow_function(flow, export):
    """Resolve a Flow export's public symbol to its underlying function."""
    pattern = (
        r"\bflow\.executable\.export\s+(?:(?:private|public)\s+)?"
        r'@([\w.$-]+)(?:\s+as\(("(?:\\.|[^"\\])*")\))?'
    )
    for match in re.finditer(pattern, flow):
        function, alias = match.groups()
        if (json.loads(alias) if alias else function) == export:
            return function
    raise RuntimeError(f"Missing Flow export {export}")


def _offset_constants(body, binding_args, constant_indices, export):
    """Identify stream allocation offsets that become zero for separate buffers.

    Stream may coalesce independent results in one allocation and pass their
    byte offsets as extra push constants. Our separate tensor allocations use
    offset zero. Trace SSA definitions, including multi-result util.assume.int,
    and reject an offset which also contributes to kernel computation. An
    assumption forwards each operand to the same result ordinal unchanged;
    byte-offset divisibility facts must not conflate it with another result
    such as a tensor extent, measured in elements rather than bytes.
    """
    definitions = {}
    expressions = {}
    operations = []
    lines = body.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if "util.assume.int" in line and ":" not in line.split("util.assume.int", 1)[1]:
            i += 1
            while i < len(lines):
                line += " " + lines[i].strip()
                if re.search(r"\s:\s", lines[i]):
                    break
                i += 1
        i += 1
        match = re.match(rf"({_SSA})(?::(\d+))?\s*=\s*(.*)", line)
        if not match:
            if line.startswith("^bb"):
                for block_arg in re.findall(rf"({_SSA})\s*:", line):
                    definitions[block_arg] = []
            if line and not line.startswith(("return", "^", "}")):
                operations.append(("", line))
            continue
        name, count, rhs = match.groups()
        op = rhs.split(None, 1)[0]
        if op == "util.assume.int":
            # Each result is its corresponding input unchanged. The printer
            # attaches either <facts> or [<facts>, ...] to that input, so
            # split only at top-level commas to preserve result ordinals.
            operands, separator, _ = rhs[len(op) :].partition(":")
            refs = [
                re.fullmatch(rf"({_SSA})\s*(?:<[^>]*>|\[[^\]]*\])", operand)
                for operand in _split(operands)
            ]
            if not separator or len(refs) != int(count or 1) or not all(refs):
                _unsupported(export, "util.assume.int operands")
            for index, ref in enumerate(refs):
                result = f"{name}#{index}" if count else name
                source = ref.group(1)
                definitions[result] = [source]
                expressions[result] = source
            continue
        if count:
            # Payload ops can return several tensors. Their math is opaque to
            # offset analysis, so conservatively share dependencies across results.
            refs = re.findall(_SSA, rhs)
            for index in range(int(count)):
                result = f"{name}#{index}"
                definitions[result] = refs
                expressions[result] = rhs
        elif op == "stream.binding.subspan":
            # The resulting dispatch tensor represents the whole binding, not
            # a use of the allocator offset by the payload computation.
            binding = re.match(r"stream\.binding\.subspan\s+(%arg\d+)\[", rhs)
            if not binding:
                _unsupported(export, f"stream binding subspan {rhs}")
            definitions[name] = [binding.group(1)]
        else:
            definitions[name] = re.findall(_SSA, rhs)
        expressions[name] = rhs
        operations.append((op, rhs))

    def deps(name, seen=None):
        """Trace an SSA value to stream function argument ordinals."""
        seen = set() if seen is None else seen
        if name in seen:
            return set()
        seen.add(name)
        match = re.fullmatch(r"%arg(\d+)", name)
        if match:
            return {int(match.group(1))}
        if name not in definitions:
            _unsupported(export, f"stream SSA value {name}")
        return set().union(*(deps(ref, seen) for ref in definitions[name]))

    def zero_value(name):
        """Evaluate an offset reconstruction with all push constants zero."""
        if re.fullmatch(r"%arg\d+", name):
            return 0
        rhs = expressions.get(name)
        if rhs is None:
            _unsupported(export, f"stream offset value {name}")
        if re.fullmatch(_SSA, rhs):
            return zero_value(rhs)
        constant = re.match(r"arith\.constant\s+(-?\d+)\s*:", rhs)
        if constant:
            return int(constant.group(1))
        unary = re.match(
            rf"arith\.(?:extui|extsi|index_castui|index_cast|trunci)\s+({_SSA})\s*:",
            rhs,
        )
        if unary:
            return zero_value(unary.group(1))
        binary = re.match(
            rf"arith\.(shli|ori|addi|subi|muli)\s+({_SSA})\s*,\s*({_SSA})\s*:", rhs
        )
        if binary:
            op, lhs, rhs = binary.groups()
            a, b = zero_value(lhs), zero_value(rhs)
            return {
                "shli": lambda: a << b,
                "ori": lambda: a | b,
                "addi": lambda: a + b,
                "subi": lambda: a - b,
                "muli": lambda: a * b,
            }[op]()
        _unsupported(export, f"stream offset expression {rhs}")

    offsets = set()
    for match in re.finditer(
        rf"stream\.binding\.subspan\s+(%arg\d+)\[({_SSA})\]", body
    ):
        binding = int(match.group(1)[4:])
        if binding not in binding_args:
            _unsupported(export, f"binding ordinal {binding}")
        if zero_value(match.group(2)) != 0:
            _unsupported(export, "nonzero fixed stream binding offset")
        offsets.update(deps(match.group(2)))
    # Offset-only constants cannot also affect an actual computation.  Ignore
    # the scalar reconstruction operations and binding metadata themselves.
    scalar_ops = {
        "arith.constant",
        "arith.extui",
        "arith.extsi",
        "arith.shli",
        "arith.ori",
        "arith.index_cast",
        "arith.index_castui",
        "arith.trunci",
        "stream.binding.subspan",
    }
    used = set()
    for op, rhs in operations:
        if op in scalar_ops:
            continue
        for ref in re.findall(_SSA, rhs):
            # Operation bodies contain region block arguments not defined here;
            # only follow values belonging to the function-level SSA graph.
            if ref in definitions or re.fullmatch(r"%arg\d+", ref):
                used.update(deps(ref))
    if offsets & used:
        _unsupported(export, "stream offset also used in computation")
    if not offsets <= constant_indices.keys():
        _unsupported(export, "non-constant stream binding offset")
    return {constant_indices[n] for n in offsets}


def _scalar_type(arg, export):
    """Return a flow scalar type, rejecting representations not in the ABI."""
    match = re.match(r"%[^:]+:\s*(index|i32|i64|f32)\s*$", arg)
    if not match:
        _unsupported(export, f"flow argument {arg}")
    return match.group(1)


def _validate_tensor(tensor, specification, export):
    """Validate the dense tensor layout and collect declared dynamic sizes."""
    match = re.search(
        r"!iree_tensor_ext\.dispatch\.tensor<(readonly|writeonly|readwrite):tensor<([^<>]+)>>",
        specification,
    )
    if not match:
        _unsupported(export, f"flow tensor type {specification}")
    parts = match.group(2).split("x")
    element = parts.pop()
    if element not in _FLOW_DTYPES:
        _unsupported(export, f"flow tensor element type {element}")
    if tensor.dtype not in _FLOW_DTYPES[element] or len(tensor.shape) != len(parts):
        raise ValueError(
            f"IREE GPU export {export}: tensor does not match {specification}"
        )
    dynamic = []
    for dim, actual in zip(parts, tensor.shape):
        if dim == "?":
            dynamic.append(actual)
        elif not dim.isdigit():
            _unsupported(export, f"flow tensor dimension {dim}")
        elif int(dim) != actual:
            raise ValueError(
                f"IREE GPU export {export}: tensor does not match {specification}"
            )
    return dynamic


def _affine_expr(expression, values, export):
    """Evaluate the integer affine expression grammar used for launch grids."""
    tokens = re.findall(r"ceildiv|floordiv|mod|[ds]\d+|\d+|[()+*\-]", expression)
    if "".join(tokens) != re.sub(r"\s+", "", expression):
        _unsupported(export, f"affine expression {expression}")
    pos = 0

    def parse(min_precedence=0):
        """Parse one affine subexpression with MLIR operator precedence."""
        nonlocal pos
        if pos >= len(tokens):
            _unsupported(export, f"affine expression {expression}")
        token = tokens[pos]
        pos += 1
        if token == "-":
            left = -parse(3)
        elif token == "(":
            left = parse()
            if pos >= len(tokens) or tokens[pos] != ")":
                _unsupported(export, f"affine expression {expression}")
            pos += 1
        elif token.isdigit():
            left = int(token)
        elif token in values:
            left = values[token]
        else:
            _unsupported(export, f"affine value {token}")
        precedence = {"+": 1, "-": 1, "*": 2, "floordiv": 2, "ceildiv": 2, "mod": 2}
        while pos < len(tokens) and precedence.get(tokens[pos], -1) >= min_precedence:
            op = tokens[pos]
            pos += 1
            right = parse(precedence[op] + 1)
            if op == "+":
                left += right
            elif op == "-":
                left -= right
            elif op == "*":
                left *= right
            elif right <= 0:
                _unsupported(export, f"affine divisor {right}")
            elif op == "ceildiv":
                left = -(-left // right)
            elif op == "floordiv":
                left //= right
            else:
                left %= right
        return left

    result = parse()
    if pos != len(tokens):
        _unsupported(export, f"affine expression {expression}")
    return result


def _grid(count_args, body, maps, workload, export):
    """Return (x,y,z) counts of workgroups from the export's host-side IR.

    ``workload`` supplies the region's integer inputs, often element counts;
    ``maps`` supplies referenced affine expressions. On GPUs, a workgroup is
    a group of threads: these results count groups, not threads or bytes. The
    separate workgroup_size metadata gives threads per group; CPU dispatch
    uses the same grid convention. Reject unsupported IR, invalid divisors,
    and returned counts outside the unsigned 32-bit launch range rather than
    guessing a launch size. The caller skips execution if any count is zero.
    """
    if len(count_args) != len(workload) + 1 or "!hal.device" not in count_args[0]:
        _unsupported(export, "workgroup count arguments")
    values = {}
    for arg, value in zip(count_args[1:], workload):
        match = re.fullmatch(r"(%[^:]+):\s*index", arg)
        if not match:
            _unsupported(export, f"workgroup argument {arg}")
        values[match.group(1)] = operator.index(value)
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        ret = re.fullmatch(
            r"hal\.return\s+(.+?)\s*:\s*index\s*,\s*index\s*,\s*index", line
        )
        if ret:
            try:
                grid = tuple(values[name] for name in _split(ret.group(1)))
            except KeyError as exc:
                _unsupported(export, f"workgroup value {exc.args[0]}")
            if len(grid) != 3 or any(v < 0 or v > 0xFFFFFFFF for v in grid):
                _unsupported(export, f"workgroup grid {grid}")
            return grid
        match = re.fullmatch(
            rf"({_SSA})\s*=\s*arith\.constant\s+(-?\d+)\s*:\s*index", line
        )
        if match:
            values[match.group(1)] = int(match.group(2))
            continue
        # nsw/nuw promise that arithmetic fits the signed/unsigned index type
        # without wrapping. They do not request saturation or different math.
        # For inputs satisfying that promise, Python's unbounded integer result
        # is the same workgroup count (the number of thread groups to launch).
        # Accept the annotation without treating it as another operation.
        match = re.fullmatch(
            rf"({_SSA})\s*=\s*arith\.(addi|subi|muli|divui|divsi|ceildivui|minui|maxui)\s+"
            rf"({_SSA})\s*,\s*({_SSA})(?:\s+overflow<(?:nsw|nuw)(?:,\s*(?:nsw|nuw))?>)?\s*:\s*index",
            line,
        )
        if match:
            dest, op, lhs, rhs = match.groups()
            a, b = values[lhs], values[rhs]
            # Unsigned division rejects non-positive divisors; signed division
            # is only undefined at zero, so negative divisors are legal.
            if op in ("divui", "ceildivui") and b <= 0 or op == "divsi" and b == 0:
                _unsupported(export, f"workgroup divisor {b}")
            # Evaluate only the selected operation: unrelated division may have
            # a zero divisor even when the requested operation is valid.
            if op == "addi":
                values[dest] = a + b
            elif op == "subi":
                values[dest] = a - b
            elif op == "muli":
                values[dest] = a * b
            elif op == "divui":
                values[dest] = a // b
            elif op == "divsi":
                # MLIR signed division truncates toward zero, unlike Python //.
                values[dest] = (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)
            elif op == "ceildivui":
                values[dest] = -(-a // b)
            elif op == "minui":
                values[dest] = min(a, b)
            else:
                values[dest] = max(a, b)
            continue
        # `index` is pointer-width in IREE: unsigned predicates compare the
        # two's-complement bit patterns of the Python ints, signed ones compare
        # them as-is. The resulting bool feeds `arith.select` below.
        match = re.fullmatch(
            rf"({_SSA})\s*=\s*arith\.cmpi\s+(eq|ne|slt|sle|sgt|sge|ult|ule|ugt|uge),\s*({_SSA})\s*,\s*({_SSA})\s*:\s*index",
            line,
        )
        if match:
            dest, predicate, lhs, rhs = match.groups()
            a, b = values[lhs], values[rhs]
            if predicate.startswith("u"):
                mask = (1 << (ctypes.sizeof(ctypes.c_void_p) * 8)) - 1
                a, b = a & mask, b & mask
            comparisons = {
                "eq": operator.eq,
                "ne": operator.ne,
                "slt": operator.lt,
                "sle": operator.le,
                "sgt": operator.gt,
                "sge": operator.ge,
                "ult": operator.lt,
                "ule": operator.le,
                "ugt": operator.gt,
                "uge": operator.ge,
            }
            values[dest] = comparisons[predicate](a, b)
            continue
        match = re.fullmatch(
            rf"({_SSA})\s*=\s*arith\.select\s+({_SSA})\s*,\s*({_SSA})\s*,\s*({_SSA})\s*:\s*index",
            line,
        )
        if match:
            dest, condition, yes, no = match.groups()
            values[dest] = values[yes if values[condition] else no]
            continue
        match = re.fullmatch(
            rf"({_SSA})\s*=\s*affine\.(apply|min|max)\s+(#[\w.$-]+)\(([^)]*)\)(?:\[([^]]*)\])?",
            line,
        )
        if match:
            dest, op, map_name, dims, symbols = match.groups()
            if map_name not in maps:
                _unsupported(export, f"affine map {map_name}")
            dim_names, symbol_names, expressions = maps[map_name]
            actual_dims, actual_symbols = _split(dims), _split(symbols or "")
            if len(dim_names) != len(actual_dims) or len(symbol_names) != len(
                actual_symbols
            ):
                _unsupported(export, f"affine map operands {map_name}")
            env = {
                name: values[value]
                for name, value in zip(
                    dim_names + symbol_names, actual_dims + actual_symbols
                )
            }
            results = [_affine_expr(expr, env, export) for expr in expressions]
            if not results or (op == "apply" and len(results) != 1):
                _unsupported(export, f"affine {op} map {map_name}")
            values[dest] = (
                min(results)
                if op == "min"
                else max(results)
                if op == "max"
                else results[0]
            )
            continue
        _unsupported(export, f"workgroup count operation {line}")
    _unsupported(export, "workgroup count without hal.return")


def _metadata(directory, executable, export, *, image_loader, backend):
    """Read the common dispatch ABI and let the backend validate its image."""
    try:
        record = json.loads((directory / "kernel_manifest.json").read_text())[
            executable
        ][export]
        stable = record["stable"]
        symbol = record["entry"]
        image_path = directory / record["file"]
    except KeyError as error:
        raise RuntimeError(
            f"Missing linked {backend} kernel: {executable}::{export}"
        ) from error
    flow = _executable((directory / "flow.mlir").read_text(), "flow", executable)
    stream = _executable(_phase(directory, "stream"), "stream", executable)
    targets = _phase(directory, "executable-targets")
    target = _executable(targets, "hal", executable)
    flow_args, _ = _function(flow, _flow_function(flow, export))
    stream_args, stream_body = _function(stream, stable)
    # HAL assigns buffer bindings and packed constants separate ordinal spaces.
    # Stream may list the constants first (or interleave them with bindings).
    binding_args, constant_indices = {}, {}
    for index, arg in enumerate(stream_args):
        if re.match(r"%[^:]+:\s*!stream\.binding\b", arg):
            binding_args[index] = arg
        elif re.fullmatch(r"%[^:]+:\s*i32", arg):
            constant_indices[index] = len(constant_indices)
        else:
            _unsupported(export, f"stream function parameter type: {arg}")
    binding_count, constant_count = len(binding_args), len(constant_indices)
    offsets = _offset_constants(stream_body, binding_args, constant_indices, export)

    match = re.search(
        rf"\bhal\.executable\.export\s+(?:public|private)\s+@{re.escape(stable)}\b.*?\bcount\s*\(",
        target,
        re.DOTALL,
    )
    if not match:
        raise RuntimeError(
            f"Missing HAL export/count for IREE {backend} export {export}"
        )
    count_args, end = _balanced(target, match.end() - 1, "(", ")")
    start = target.find("{", end)
    count_body, end = _balanced(target, start, "{", "}")
    # GPU exports always carry launch attributes; CPU exports may omit them.
    attr_match = re.match(r"\s*<([^>]+)>", target[end:])
    if not attr_match and backend != "CPU":
        _unsupported(export, "missing workgroup launch attributes")
    attrs = attr_match.group(1) if attr_match else ""
    size_match = re.search(r"workgroup_size\s*=\s*\[([^]]+)\]", attrs)
    if not size_match:
        if backend != "CPU":
            _unsupported(export, "missing workgroup_size")
        # Local CPU dispatch defaults unspecified workgroup dimensions to 1.
        block = (1, 1, 1)
    else:
        sizes = _split(size_match.group(1))
        if len(sizes) != 3 or any(
            not re.fullmatch(r"\d+\s*:\s*index", x) for x in sizes
        ):
            _unsupported(export, f"workgroup_size {size_match.group(1)}")
        block = tuple(int(x.split(":")[0]) for x in sizes)
    shared_match = re.search(r"workgroup_local_memory\s*=\s*(\d+)", attrs)
    shared = int(shared_match.group(1)) if shared_match else 0
    maps = {}
    for m in re.finditer(
        r"^(#[\w.$-]+)\s*=\s*affine_map<\(([^)]*)\)(?:\[([^]]*)\])?\s*->\s*\(([^>]*)\)>",
        targets,
        re.MULTILINE,
    ):
        maps[m.group(1)] = (
            _split(m.group(2)),
            _split(m.group(3) or ""),
            _split(m.group(4)),
        )

    image, aligns = image_loader(
        image_path,
        target,
        stable,
        list(binding_args.values()),
        binding_count,
        constant_count,
        export,
        symbol,
    )
    return (
        flow_args,
        binding_count,
        constant_count,
        offsets,
        _split(count_args),
        count_body,
        maps,
        block,
        shared,
        image,
        symbol,
        aligns,
    )


def _pack_scalar(value, kind, export):
    """Pack flow scalar arguments into IREE's little-endian 32-bit constants."""
    if kind == "f32":
        return [ctypes.c_uint32.from_buffer_copy(ctypes.c_float(value)).value]
    try:
        number = operator.index(value)
    except TypeError:
        _unsupported(export, f"{kind} scalar {type(value).__name__}")
    bits = 64 if kind in ("index", "i64") else 32
    if number < -(1 << (bits - 1)) or number >= (1 << bits):
        _unsupported(export, f"{kind} scalar outside {bits}-bit range")
    number &= (1 << bits) - 1
    return [number & 0xFFFFFFFF, number >> 32] if bits == 64 else [number]


def _empty_aligned(shape, dtype, device, alignment):
    """Allocate a dense result whose starting address can meet byte alignment.

    ``shape`` counts elements along each axis; ``alignment`` is a positive
    power of two in BYTES from validated binding metadata. For requests above
    64 bytes, reserve padding in elements (converting with ``dtype.itemsize``)
    and select an aligned subview without copying data. Smaller requests use
    the ordinary allocator; the caller checks every actual pointer before a
    nonempty launch. Empty results need no usable launch address.
    """
    if alignment <= 64 or not (count := prod(shape)):
        return torch.empty(shape, dtype=dtype, device=device)
    # PyTorch's normal allocator need not match alignment inferred from an
    # IREE suballocation. Slice into one padded allocation rather than copy.
    itemsize = dtype.itemsize
    storage = torch.empty(count + alignment // itemsize - 1, dtype=dtype, device=device)
    start = (-storage.data_ptr() % alignment) // itemsize
    return storage.narrow(0, start, count).view(shape)


def _create_kernel(executable, export, metadata, launch, backend, module):
    """Build an FX callable with the shared Flow ABI and the given launch callback."""
    (
        flow_args,
        binding_count,
        constant_count,
        offsets,
        count_args,
        count_body,
        maps,
        block,
        shared,
        image,
        symbol,
        aligns,
    ) = metadata

    def kernel(
        *args,
        workload,
        argument_dims,
        result_shapes,
        result_dtypes,
        tied_operands,
        result_device=None,
    ):
        """Allocate outputs and dispatch on the input or explicit result device.

        Result shapes and argument_dims count tensor elements, whereas binding
        alignments and shared-memory size count bytes. ``workload`` feeds the
        group-count region; it is not itself the final launch grid. A tied
        result reuses args[tied] instead of allocating independent storage.
        ``result_device`` supplies the device when no input tensor exists.
        """
        device_label = "CPU" if backend == "cpu" else "GPU"
        # Dynamic shape operands are metadata, not extra kernel constants.
        if len(result_shapes) != len(result_dtypes) or len(result_shapes) != len(
            tied_operands
        ):
            raise ValueError(
                f"IREE {device_label} export {export}: inconsistent result metadata"
            )
        if len(flow_args) < len(args):
            _unsupported(export, "flow argument count")
        tensors = [arg for arg in args if isinstance(arg, torch.Tensor)]
        # Constant-only dispatches have no input tensor to identify the GPU.
        # Reassembly supplies the graph's source device instead of guessing one.
        if tensors:
            device = tensors[0].device
        elif result_device is not None:
            device = torch.device(result_device)
        elif backend == "cpu":
            device = torch.device("cpu")
        else:
            _unsupported(export, f"missing {backend.upper()} tensor device")
        if device.type != ("cpu" if backend == "cpu" else "cuda"):
            _unsupported(export, f"missing {backend.upper()} tensor device")
        if any(tensor.device != device for tensor in tensors):
            _unsupported(export, "mixed input devices")
        if any(not tensor.is_contiguous() for tensor in tensors):
            _unsupported(export, "non-contiguous tensor binding")
        inputs, scalars, dynamic_dims = [], [], []
        for arg, specification in zip(args, flow_args):
            if "!iree_tensor_ext.dispatch.tensor<" in specification:
                if not isinstance(arg, torch.Tensor):
                    _unsupported(export, f"non-tensor binding {specification}")
                dynamic_dims.extend(_validate_tensor(arg, specification, export))
                inputs.append(arg)
            else:
                scalars.extend(
                    _pack_scalar(arg, _scalar_type(specification, export), export)
                )
        if [operator.index(dim) for dim in argument_dims] != dynamic_dims:
            raise ValueError(
                f"IREE {device_label} export {export}: argument dimensions do not match tensors"
            )
        outputs, new_outputs = [], []
        device_context = (
            contextlib.nullcontext() if backend == "cpu" else torch.cuda.device(device)
        )
        with device_context:
            output_alignments = islice(aligns, len(inputs), None)
            for shape, dtype, tied in zip(result_shapes, result_dtypes, tied_operands):
                shape = tuple(operator.index(dim) for dim in shape)
                if any(dim < 0 for dim in shape):
                    raise ValueError(
                        f"IREE {device_label} export {export}: negative output shape {shape}"
                    )
                if tied == -1:
                    # Check for malformed result/binding counts below before
                    # launching, even if an extra result has no alignment entry.
                    alignment = next(output_alignments, 1)
                    out = _empty_aligned(shape, dtype, device, alignment)
                    new_outputs.append(out)
                else:
                    if (
                        not isinstance(tied, int)
                        or tied < 0
                        or tied >= len(args)
                        or not isinstance(args[tied], torch.Tensor)
                    ):
                        _unsupported(export, f"tied operand {tied}")
                    out = args[tied]
                    if out.dtype != dtype or tuple(out.shape) != shape:
                        _unsupported(
                            export, f"tied operand {tied} result shape or dtype"
                        )
                outputs.append(out)
            output_specs = flow_args[len(args) :]
            if len(output_specs) != len(new_outputs) or any(
                "!iree_tensor_ext.dispatch.tensor<" not in spec for spec in output_specs
            ):
                _unsupported(export, "flow result binding signature")
            for output, specification in zip(new_outputs, output_specs):
                _validate_tensor(output, specification, export)
            bindings = inputs + new_outputs
            if len(bindings) != binding_count:
                _unsupported(
                    export, f"binding count {len(bindings)} != {binding_count}"
                )
            constants = []
            scalar_iter = iter(scalars)
            for index in range(constant_count):
                if index in offsets:
                    constants.append(0)
                else:
                    try:
                        constants.append(next(scalar_iter))
                    except StopIteration:
                        _unsupported(export, "missing flow scalar constants")
            if next(scalar_iter, None) is not None:
                _unsupported(export, "unmapped flow scalar constants")
            grid = _grid(count_args, count_body, maps, workload, export)
            if all(grid):
                # data_ptr() names the logical first element, including any
                # view offset. Check this address, not the allocation's base:
                # contiguous storage need not start on the required byte boundary.
                for tensor, alignment in zip(bindings, aligns):
                    if not tensor.data_ptr():
                        _unsupported(export, "null tensor binding in nonempty launch")
                    if tensor.data_ptr() % alignment:
                        _unsupported(export, f"binding alignment {alignment}")
                if backend == "cpu":
                    # The synchronous call retains tensors and host arrays until return.
                    launch(
                        image, symbol, shared, grid, block, bindings, constants, export
                    )
                else:
                    stream = torch.cuda.current_stream(device)
                    # PyTorch's stream allocator must keep every input and output
                    # alive until this externally issued kernel has completed.
                    for tensor in bindings:
                        tensor.record_stream(stream)
                    # Driver kernelParams points to host storage for each argument;
                    # pointers are 64-bit, followed by IREE's 32-bit constants.
                    values = [ctypes.c_uint64(t.data_ptr()) for t in bindings]
                    values.extend(ctypes.c_uint32(c) for c in constants)
                    params = (ctypes.c_void_p * len(values))(
                        *(ctypes.addressof(value) for value in values)
                    )
                    launch(image, symbol, shared, grid, block, stream, params, export)
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    kernel.__name__ = re.sub(r"\W", "_", f"iree_{backend}_{executable}_{export}")
    kernel.__module__ = module
    # The reconstructed value-semantic graph may pack misaligned input views.
    # Keep the launcher's own checks strict for direct callers of this function.
    kernel.binding_alignments = aligns
    return kernel
