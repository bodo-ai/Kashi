import torch
from kashi.iree_backend import compile_iree_backend

VLLM_MODE = "hip" if torch.version.hip else "cuda" if torch.version.cuda else "native"


def _input_ids_index(gm):
    placeholders = gm.graph.find_nodes(op="placeholder")
    matches = [i for i, n in enumerate(placeholders) if "input_ids" in n.name.lower()]
    assert len(matches) == 1, f"expected one input_ids placeholder, found {matches}"
    return matches[0]


class BackendSpy:
    def __init__(self):
        self.calls = []

    def __call__(self, gm, example_inputs):
        fn = compile_iree_backend(gm, example_inputs)
        self.calls.append((gm, fn))
        return fn


class _VllmSpy(BackendSpy):
    def __init__(self):
        super().__init__()
        self.token_counts = []
        self.launches = 0

    def clear(self):
        self.calls.clear()
        self.token_counts.clear()
        self.launches = 0

    def record_launches(self, monkeypatch):
        monkeypatch.setenv("KASHI_IREE_EXECUTION", VLLM_MODE)
        if VLLM_MODE == "native":
            from kashi import iree_cpu

            launch = iree_cpu._launch_cpu

            def record_launch(*args):
                launch(*args)
                self.launches += 1

            monkeypatch.setattr(iree_cpu, "_launch_cpu", record_launch)
            return

        if VLLM_MODE == "hip":
            from kashi import iree_hip as launcher

            launch_api = "hipModuleLaunchKernel"
        else:
            from kashi import iree_cuda as launcher

            launch_api = "cuLaunchKernel"
        check = launcher._check

        def record_check(lib, name, status):
            check(lib, name, status)
            if name == launch_api:
                self.launches += 1

        monkeypatch.setattr(launcher, "_check", record_check)

    def __call__(self, gm, example_inputs):
        fn = super().__call__(gm, example_inputs)
        compilation = fn.compilation
        assert compilation.execution_mode == VLLM_MODE
        assert compilation.vmfb_path is not None and compilation.vmfb_path.is_file()
        if VLLM_MODE == "cuda":
            assert compilation.ptx_files
        elif VLLM_MODE == "hip":
            assert compilation.hsaco_files
        input_index = _input_ids_index(gm)

        def run(*args):
            before = self.launches
            outputs = fn(*args)
            assert self.launches > before, "no IREE kernel launch during graph call"
            self.token_counts.append(args[input_index].shape[0])
            return outputs

        return run


VLLM_SPY = _VllmSpy()
VLLM_BACKEND = f"{__name__}.spy_iree_backend"


def spy_iree_backend(gm, example_inputs):
    return VLLM_SPY(gm, example_inputs)
