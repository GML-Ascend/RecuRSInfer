from importlib.util import module_from_spec, spec_from_file_location


def load_patch_module():
    spec = spec_from_file_location("qwen4_lightning_patch", "tools/patch_qwen4_lightning_metadata.py")
    assert spec and spec.loader
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_qwen4_lightning_patch_is_idempotent(tmp_path):
    module = load_patch_module()
    target = tmp_path / "input_adapter.py"
    target.write_text("""torch.ops.cann_ops_transformer.lightning_indexer_metadata(\n            batch_size=requests,\n            **common,\n        )\n""")

    assert module.patch(target) is True
    patched = target.read_text()
    assert module.MARKER[0] in patched
    assert module.MARKER[1] in patched
    assert module.patch(target) is False
