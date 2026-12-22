from iree.compiler import ir


def read_partition(directory):
    module = ir.Module.parse((directory / "partitioned.mlir").read_text(), ir.Context())
    assert module.operation.verify()
    blocks = {}
    for function in module.body.operations:
        assert function.operation.name == "func.func"
        name = ir.StringAttr(function.attributes["sym_name"]).value
        assert name not in blocks
        (blocks[name],) = function.regions[0].blocks
    main = blocks.pop("main")
    calls = [
        ir.FlatSymbolRefAttr(op.attributes["callee"]).value
        for op in main.operations
        if op.operation.name == "func.call"
    ]
    assert len(calls) == len(blocks)
    assert set(calls) == blocks.keys()
    return module, main, blocks


def main_op_names(directory):
    _module, main, _ = read_partition(directory)
    return [op.operation.name for op in main.operations]


def segment_locations(directory):
    _module, _, segments = read_partition(directory)
    return [str(op.location) for block in segments.values() for op in block.operations]
