"""Local, single-writer archive of observed specifications and reproducible calls."""

import csv
import gzip
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO

import numpy as np

from ...records import check, read
from ...replay import digest, save
from .replay import Case, _signature, verify


def specifications(path, op):
    """Enumerate a complete rank/window CSV independently of the queue's hotspot limit."""
    opener = gzip.open if path.suffix == ".gz" else open
    counts = Counter()
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row.get("OP Type") or row.get("Type", "")).strip() != op:
                continue
            key = tuple(
                row.get(field, "").strip('" ')
                for field in ("Input Shapes", "Input Data Types", "Output Shapes", "Input Formats")
            )
            counts[key] += 1
    for (inputs, types, outputs, formats), count in sorted(counts.items()):
        yield (
            {"op": op, "input_shapes": inputs, "input_types": types, "output_shapes": outputs},
            formats,
            count,
        )


def _array(tensor):
    if isinstance(tensor, np.ndarray):
        check(tensor.dtype.kind in "biuf", "Unsupported array type")
        return tensor
    host = tensor.detach().cpu()
    if str(host.dtype) == "torch.bfloat16":
        import torch

        host = host.view(torch.uint16)
    return host.numpy()


def _checksum(array):
    return sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def _pack(tensor, blobs, key, reference=None):
    if tensor is None:
        return None
    array = _array(tensor)
    result = {"signature": _signature((tensor,))[0], "torch": not isinstance(tensor, np.ndarray)}
    if reference is not None:
        result.update(reference=reference, checksum=_checksum(array))
    else:
        check(array.flags.c_contiguous or array.flags.f_contiguous, "Unsupported archive layout")
        blobs[key] = array
        result["key"] = key
    return result


def _unpack(item, blobs, resolve):
    if item is None:
        return None
    shape, dtype, strides, device = item["signature"]
    if "reference" in item:
        check(callable(resolve), "Weight resolver required")
        tensor = resolve(item["reference"])
        check(isinstance(tensor, np.ndarray) != item["torch"], "Weight framework changed")
        check(_checksum(_array(tensor)) == item["checksum"], "Weight content changed")
    else:
        tensor = blobs[item["key"]]
        if item["torch"]:
            import torch

            tensor = torch.from_numpy(tensor)
            if dtype == "BF16":
                tensor = tensor.view(torch.bfloat16)
            tensor = tensor.to(device)
    check(
        _signature((tensor,))[0] == (tuple(shape), dtype, tuple(strides), device),
        "Restored tensor layout changed",
    )
    return tensor


class Archive:
    """One local archive per run. References are opaque keys for a trusted resolver."""

    def __init__(self, root):
        self.root = root
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = root / "cases.json"
        self.entries = read(self.path) if self.path.exists() else {}
        for key, entry in self.entries.items():
            check(digest(entry["sample"]) == key, "Corrupt sample metadata")

    def record(
        self,
        window,
        spec,
        *,
        phase,
        rank,
        formats,
        layer=None,
        case=None,
        weights=None,
        count=1,
        reason="missing tensors",
        routing=None,
        step=None,
    ):
        """Record each occurrence once, either as a snapshot or as missing evidence."""
        check(window and phase and type(rank) is int and rank >= 0, "Invalid window or rank")
        check(type(count) is int and count > 0, "Invalid occurrence count")
        sample = {
            "window": window,
            "phase": phase,
            "rank": rank,
            "layer": layer,
            "operator": spec,
            "formats": formats,
            "routing": routing,
        }
        if case is None:
            check(reason, "Missing rejection reason")
            sample["missing"] = reason
        else:
            check(_signature(case.inputs) == case.route.signature, "Snapshot layout changed")
            weights = weights or {}
            check(
                all(
                    type(i) is int
                    and 0 <= i < len(case.inputs)
                    and case.inputs[i] is not None
                    and isinstance(name, str)
                    and name
                    for i, name in weights.items()
                ),
                "Invalid weight reference",
            )
            blobs = {}
            inputs = [_pack(t, blobs, f"x{i}", weights.get(i)) for i, t in enumerate(case.inputs)]
            outputs = [_pack(t, blobs, f"y{i}") for i, t in enumerate(case.expected)]
            buf = BytesIO()
            np.savez(buf, **blobs)
            raw = buf.getvalue()
            blob = sha256(raw).hexdigest()
            path = self.root / (blob + ".npz")
            if not path.exists():
                with path.open("xb") as out:
                    out.write(raw)
            sample.update(
                blob=blob,
                task_id=case.task_id,
                route_id=case.route_id,
                context=case.route.context,
                inputs=inputs,
                outputs=outputs,
            )
        key = digest(sample)
        entry = self.entries.setdefault(key, {"sample": sample, "count": 0})
        entry["count"] += count
        if step is not None:
            entry.setdefault("steps", []).append(step)
        return key

    def flush(self):
        save(self.path, self.entries)
        save(self.root / "coverage.json", self.coverage())

    def load(self, key, task, resolve=None):
        sample = self.entries[key]["sample"]
        check(key == digest(sample), "Corrupt sample metadata")
        check("blob" in sample, sample.get("missing", "Missing snapshot"))
        check(
            task["task_id"] == sample["task_id"] and task["operator"] == sample["operator"],
            "Wrong archive task",
        )
        blob = sample["blob"]
        check(len(blob) == 64 and all(c in "0123456789abcdef" for c in blob), "Bad blob key")
        raw = (self.root / (blob + ".npz")).read_bytes()
        check(sha256(raw).hexdigest() == blob, "Corrupt snapshot")
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            args = [_unpack(t, data, resolve) for t in sample["inputs"]]
            expected = [_unpack(t, data, resolve) for t in sample["outputs"]]
        case = Case.capture(task, args, expected, context=sample["context"])
        check(case.route_id == sample["route_id"], "Restored route changed")
        return case

    def evaluate(self, key, task, reference, candidate, *, resolve=None, **options):
        entry = self.entries[key]
        entry.pop("result", None)
        try:
            case = self.load(key, task, resolve)
            receipt = verify(task, case, reference, candidate, **options)
        except Exception as error:
            entry["result"] = {"rejected": str(error)}
            raise
        entry["result"] = {"receipt": receipt}
        return receipt

    def coverage(self):
        windows = defaultdict(list)
        for entry in self.entries.values():
            windows[entry["sample"]["window"]].append(entry)
        report = {}
        for window, entries in windows.items():
            reasons = Counter()
            specs, routes = set(), set()
            observed = saved = replayed = rejected = 0
            for entry in entries:
                s, n = entry["sample"], entry["count"]
                specs.add(digest([s["operator"], s["formats"], s["phase"], s["rank"]]))
                observed += n
                if "missing" in s:
                    reasons[s["missing"]] += n
                    continue
                saved += n
                routes.add(s["route_id"])
                result = entry.get("result", {})
                if "receipt" in result or "different" in result:
                    replayed += n
                if "rejected" in result:
                    rejected += n
                    reasons[result["rejected"]] += n
            report[window] = {
                "observed": observed,
                "specifications": len(specs),
                "saved": saved,
                "saved_routes": len(routes),
                "unique_saved": sum("blob" in e["sample"] for e in entries),
                "replayed": replayed,
                "missing": observed - saved,
                "rejected": rejected,
                "reasons": dict(reasons),
            }
        return report
