"""Fixed unchunked two-token eager diagnostic, launched with the local Qwen4 environment."""

import os
from argparse import ArgumentParser
from pathlib import Path

from ...level1.distributed.topology import check_devices
from ...records import check
from ...replay import save


class Probe:
    """Install only in the private, eager workers of this diagnostic."""

    def gmm_arm(self, root, label):
        import torch
        import torch_npu
        from safetensors.torch import save_file

        check(not hasattr(self, "_base_gmm"), "Probe already active")
        check(torch.distributed.get_world_size() == 2, "Expected TP2")
        rank = torch.distributed.get_rank()
        folder = Path(root) / label / f"rank{rank}"
        folder.mkdir(parents=True, exist_ok=False)
        self._base_gmm = torch_npu.npu_grouped_matmul
        self._calls = []
        self._pointers = {}

        def wrapped(*args, **kw):
            y = self._base_gmm(*args, **kw)
            i = len(self._calls)
            step, slot = divmod(i, 80)
            layer, op = divmod(slot, 2)
            check(step < 2, "Unexpected additional step")
            check(
                not args
                and set(kw)
                == {
                    "x",
                    "weight",
                    "bias",
                    "split_item",
                    "group_type",
                    "group_list",
                    "group_list_type",
                }
                and len(kw["x"]) == len(kw["weight"]) == len(y) == 1
                and kw["bias"] is None
                and kw["split_item"] == 2
                and kw["group_type"] == 0
                and kw["group_list_type"] in (0, 1),
                "Unexpected options",
            )
            x, w, gl = kw["x"][0], kw["weight"][0], kw["group_list"]
            check(
                x.dtype == w.dtype == y[0].dtype == torch.bfloat16 and gl.dtype == torch.int64,
                "Expected BF16 GMM and int64 routing",
            )
            check(
                self._pointers.setdefault(slot, w.data_ptr()) == w.data_ptr(), "Inconsistent layer"
            )
            info = {
                "layer": layer,
                "gmm": op + 1,
                "step": step,
                "kind": kw["group_list_type"],
                "x": list(x.shape),
                "w": list(w.shape),
                "y": list(y[0].shape),
                "format": [int(torch_npu.get_npu_format(t)) for t in (x, w, gl, y[0])],
                "strides": [list(t.stride()) for t in (x, w, gl, y[0])],
            }
            data = {
                "x": x.cpu().contiguous(),
                "gl": gl.cpu().contiguous(),
                "y": y[0].cpu().contiguous(),
            }
            if step == 0:
                data["probe"] = w[:, ::32, ::32].contiguous().cpu()
            save_file(data, str(folder / f"{i}.safetensors"))
            self._calls.append(info)
            return y

        torch_npu.npu_grouped_matmul = wrapped
        self._where = folder

    def gmm_finish(self):
        import torch_npu

        torch_npu.npu_grouped_matmul = self._base_gmm
        del self._base_gmm
        save(self._where / "calls.json", self._calls)
        return len(self._calls), len(set(self._pointers.values()))


def capture(model, root):
    check_devices(os.getenv("ASCEND_RT_VISIBLE_DEVICES", ""))
    import torch
    from vllm import LLM, SamplingParams

    torch.set_num_threads(3)
    root = root.resolve()
    root.mkdir(mode=0o700, exist_ok=False, parents=True)
    model = model.resolve()
    llm = LLM(
        model=str(model),
        tokenizer=str(model / "tokenizer-compat"),
        tensor_parallel_size=2,
        data_parallel_size=1,
        language_model_only=True,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.80,
        seed=20261029,
        generation_config="vllm",
        safetensors_load_strategy="prefetch",
        enable_prefix_caching=False,
        async_scheduling=False,
        enforce_eager=True,
        worker_extension_cls="recursinfer.level0.operators.qwen_capture.Probe",
    )
    tokenizer = llm.get_tokenizer()
    ids = tokenizer.encode("Please respond with the number 123. ", add_special_tokens=False)
    settings = SamplingParams(temperature=0, max_tokens=2, ignore_eos=True, detokenize=False)
    for label, n, width in [("b1", 1, 4), ("b16", 16, 4), ("b64", 64, 4), ("long", 1, 1024)]:
        prompts = [
            {"prompt_token_ids": (ids * width)[: width - 1] + [ids[i % len(ids)]]} for i in range(n)
        ]
        llm.collective_rpc("gmm_arm", args=(str(root), label))
        try:
            llm.sleep(level=0, mode="keep")
            for p in prompts:
                llm.llm_engine.add_request(str(next(llm.request_counter)), p, settings)
            llm.wake_up(tags=["scheduling"])
            outputs = {}
            while llm.llm_engine.has_unfinished_requests():
                for r in llm.llm_engine.step():
                    if r.finished:
                        outputs[r.request_id] = list(r.outputs[0].token_ids)
        finally:
            stats = llm.collective_rpc("gmm_finish")
        save(
            root / label / "batch.json",
            {"batch": n, "width": width, "prompts": prompts, "outputs": outputs, "stats": stats},
        )
        print("CAPTURED", label, len(outputs), stats, flush=True)
        check(len(stats) == 2 and all(tuple(s) == (160, 80) for s in stats), "Incomplete GMM trace")
        check(
            len(outputs) == n and all(len(v) == 2 for v in outputs.values()), "Requests incomplete"
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    capture(**vars(parser.parse_args()))
