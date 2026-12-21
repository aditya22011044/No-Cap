#!/usr/bin/env python3
"""GPU / system diagnostics for NO-CAP AI.

Prints a human-readable report (or JSON with ``--json``) covering the interpreter,
conda environment, torch/CUDA availability, an actual small GPU forward/backward
computation, BF16 support, memory and disk usage, and writable output dirs.

Importing optional dependencies (torch, psutil) is guarded: the script degrades
gracefully and never crashes when they are absent. Exit status is 0 whenever the
report could be produced (including the "no GPU" case); it is non-zero only on a
hard, unexpected error.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.paths import get_paths  # noqa: E402  (path bootstrap above)

_RUNTIME_ATTRS = (
    "processed_data",
    "normalized",
    "nocap_bench",
    "features",
    "checkpoints",
    "saved_models",
    "artifacts",
    "dataset_audit",
    "research",
    "benchmarks",
    "reports",
    "cache",
    "uploads",
)


def _module_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001 - defensive
        return False


def _bytes_to_gib(value: Any) -> Any:
    try:
        return round(float(value) / (1024 ** 3), 3)
    except (TypeError, ValueError):
        return None


def python_info() -> Dict[str, Any]:
    return {
        "executable": sys.executable,
        "version": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "virtual_env": os.environ.get("VIRTUAL_ENV"),
    }


def _cudnn_version(torch: Any) -> Any:
    try:
        cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
        if cudnn is None or not getattr(cudnn, "is_available", lambda: False)():
            return None
        return cudnn.version()
    except Exception:  # noqa: BLE001 - defensive
        return None


def torch_info() -> Dict[str, Any]:
    if not _module_present("torch"):
        return {
            "torch_installed": False,
            "note": "torch is not installed in this interpreter (expected on CPU/login nodes).",
        }

    import torch

    info: Dict[str, Any] = {
        "torch_installed": True,
        "torch_version": getattr(torch, "__version__", None),
        "torchvision_version": None,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
        "cudnn_version": _cudnn_version(torch),
        "gpu_count": 0,
        "devices": [],
        "arch_list": None,
        "bf16_supported": None,
        "forward_backward": None,
    }

    if _module_present("torchvision"):
        try:
            import torchvision

            info["torchvision_version"] = getattr(torchvision, "__version__", None)
        except Exception as exc:  # noqa: BLE001 - version probe only
            info["torchvision_version"] = f"unavailable: {exc}"

    if torch.cuda.is_available():
        info["gpu_count"] = int(torch.cuda.device_count())
        try:
            info["arch_list"] = list(torch.cuda.get_arch_list())
        except Exception:  # noqa: BLE001 - older/odd builds
            info["arch_list"] = None
        is_bf16 = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(is_bf16):
            try:
                info["bf16_supported"] = bool(is_bf16())
            except Exception:  # noqa: BLE001 - defensive
                info["bf16_supported"] = None

        for index in range(info["gpu_count"]):
            props = torch.cuda.get_device_properties(index)
            device: Dict[str, Any] = {
                "index": index,
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "total_memory_gib": _bytes_to_gib(props.total_memory),
            }
            mem_get_info = getattr(torch.cuda, "mem_get_info", None)
            if callable(mem_get_info):
                try:
                    free, total = mem_get_info(index)
                    device["free_memory_gib"] = _bytes_to_gib(free)
                    device["total_memory_gib"] = _bytes_to_gib(total)
                except Exception:  # noqa: BLE001 - defensive
                    pass
            info["devices"].append(device)

    # An actual computation (small) to prove the runtime works end to end.
    info["forward_backward"] = _run_forward_backward(torch)
    return info


def _run_forward_backward(torch: Any) -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        tensor = torch.randn(256, 256, device=device, requires_grad=True)
        output = (tensor @ tensor).sum()
        output.backward()
        finite = bool(torch.isfinite(output).item())
        return {
            "ok": True,
            "device": device,
            "result": float(output.detach().cpu().item()),
            "finite": finite,
            "grad_ok": tensor.grad is not None,
        }
    except Exception as exc:  # noqa: BLE001 - report, never raise
        return {"ok": False, "device": device, "error": str(exc)}


def cpu_memory() -> Dict[str, Any]:
    if _module_present("psutil"):
        try:
            import psutil

            vm = psutil.virtual_memory()
            return {
                "total_gib": _bytes_to_gib(vm.total),
                "available_gib": _bytes_to_gib(vm.available),
                "percent_used": float(vm.percent),
                "source": "psutil",
            }
        except Exception as exc:  # noqa: BLE001 - fall through
            note = f"psutil error: {exc}"
    else:
        note = "psutil not installed"

    # Linux fallback (compute/login nodes): /proc/meminfo.
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            values: Dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if ":" not in line:
                    continue
                key, _, raw = line.partition(":")
                parts = raw.strip().split()
                if parts:
                    values[key.strip()] = int(parts[0]) * 1024  # kB -> bytes
            total = values.get("MemTotal")
            available = values.get("MemAvailable")
            return {
                "total_gib": _bytes_to_gib(total),
                "available_gib": _bytes_to_gib(available),
                "percent_used": (
                    round(100.0 * (1 - available / total), 1)
                    if total and available
                    else None
                ),
                "source": "/proc/meminfo",
            }
        except Exception:  # noqa: BLE001 - defensive
            pass
    return {"source": "unavailable", "note": note}


def disk_info(paths: Any) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for attr in _RUNTIME_ATTRS:
        target = Path(getattr(paths, attr))
        probe = target
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        key = str(probe)
        if key in seen:
            continue
        try:
            usage = shutil.disk_usage(probe)
            seen[key] = {
                "anchor": key,
                "total_gib": _bytes_to_gib(usage.total),
                "used_gib": _bytes_to_gib(usage.used),
                "free_gib": _bytes_to_gib(usage.free),
            }
        except Exception as exc:  # noqa: BLE001 - defensive
            seen[key] = {"anchor": key, "error": str(exc)}
    return list(seen.values())


def writable_dirs(paths: Any) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for attr in _RUNTIME_ATTRS:
        target = Path(getattr(paths, attr))
        entry: Dict[str, Any] = {"name": attr, "path": str(target), "exists": target.exists()}
        try:
            target.mkdir(parents=True, exist_ok=True)
            probe = target / ".nocap_write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            entry["writable"] = True
        except Exception as exc:  # noqa: BLE001 - report writability problems
            entry["writable"] = False
            entry["error"] = str(exc)
        results.append(entry)
    return results


def build_report() -> Dict[str, Any]:
    paths = get_paths()
    torch_report = torch_info()
    # Non-fatal warnings (reported, never raised).
    warnings: List[str] = []
    if not torch_report.get("torch_installed"):
        warnings.append("torch not installed: run scripts/setup_environment.sh on the GPU node.")
    elif not torch_report.get("cuda_available"):
        warnings.append("torch present but CUDA is not available on this node.")
    return {
        "project_root": str(paths.root),
        "python": python_info(),
        "torch": torch_report,
        "cpu_memory": cpu_memory(),
        "disk": disk_info(paths),
        "writable_dirs": writable_dirs(paths),
        "warnings": warnings,
    }


def _print_human(report: Dict[str, Any]) -> None:
    py = report["python"]
    print("NO-CAP AI — GPU / system diagnostics")
    print("=" * 44)
    print(f"project root : {report['project_root']}")
    print(f"python       : {py['executable']} ({py['version']}, {py['implementation']})")
    print(f"platform     : {py['platform']}")
    print(f"conda env    : {py['conda_env'] or '-'}")
    print(f"virtualenv   : {py['virtual_env'] or '-'}")

    torch_report = report["torch"]
    print("\ntorch")
    print("-" * 44)
    if not torch_report.get("torch_installed"):
        print("  torch is NOT installed (expected on CPU/login nodes).")
    else:
        print(f"  torch          : {torch_report.get('torch_version')}")
        print(f"  torchvision    : {torch_report.get('torchvision_version')}")
        print(f"  CUDA runtime   : {torch_report.get('cuda_version')}")
        print(f"  cuDNN          : {torch_report.get('cudnn_version')}")
        print(f"  CUDA available : {torch_report.get('cuda_available')}")
        print(f"  GPU count      : {torch_report.get('gpu_count')}")
        print(f"  arch list      : {torch_report.get('arch_list')}")
        print(f"  BF16 supported : {torch_report.get('bf16_supported')}")
        for device in torch_report.get("devices", []):
            print(
                f"    [{device['index']}] {device['name']} "
                f"cc={device['compute_capability']} "
                f"total={device.get('total_memory_gib')} GiB "
                f"free={device.get('free_memory_gib')} GiB"
            )
        fb = torch_report.get("forward_backward")
        print(f"  forward/backward: {fb}")

    print("\ncpu memory")
    print("-" * 44)
    print(f"  {report['cpu_memory']}")

    print("\ndisk (unique anchors)")
    print("-" * 44)
    for entry in report["disk"]:
        print(
            f"  {entry['anchor']}: total={entry.get('total_gib')} GiB "
            f"used={entry.get('used_gib')} GiB free={entry.get('free_gib')} GiB"
            + (f" ERROR={entry.get('error')}" if entry.get("error") else "")
        )

    print("\nwritable output dirs")
    print("-" * 44)
    for entry in report["writable_dirs"]:
        status = "OK" if entry.get("writable") else "FAIL"
        print(f"  [{status}] {entry['name']}: {entry['path']}"
              + (f" ({entry['error']})" if entry.get("error") else ""))

    if report["warnings"]:
        print("\nwarnings")
        print("-" * 44)
        for warning in report["warnings"]:
            print(f"  - {warning}")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NO-CAP AI GPU / system diagnostics.")
    parser.add_argument("--json", action="store_true", help="emit the report as JSON.")
    args = parser.parse_args(argv)

    try:
        report = build_report()
    except Exception as exc:  # noqa: BLE001 - hard error path
        print(f"[gpu_diagnostics] hard error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        _print_human(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
