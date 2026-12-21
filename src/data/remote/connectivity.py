"""Connectivity diagnostics for remote dataset access.

Each check is independent and returned inside a single structured report. The
report explicitly records the node context it was produced on: connectivity on a
login node does NOT imply connectivity on compute nodes, so this must be re-run
there.
"""

from __future__ import annotations

import os
import socket
import urllib.error
import urllib.request
from typing import Any, Optional

from src.data.remote.credentials import credential_source, has_credentials
from src.data.remote.streaming_reader import supports_range
from src.utils.logging_utils import get_logger

__all__ = ["ConnectivityChecker", "connectivity_report"]

_LOGGER = get_logger(__name__)


class ConnectivityChecker:
    """Run individual connectivity/authorisation checks on demand."""

    def __init__(self, *, timeout: float = 20.0, node_context: Optional[str] = None) -> None:
        self._timeout = timeout
        self._node_context = node_context or os.environ.get("NOCAP_NODE", "unknown")

    # ---- Individual checks -------------------------------------------------
    def dns_resolution(self, host: str) -> dict[str, Any]:
        """Resolve ``host`` and report the resolved address (or the failure)."""

        try:
            address = socket.gethostbyname(host)
            return {"check": "dns_resolution", "host": host, "ok": True, "address": address}
        except socket.gaierror as exc:
            return {"check": "dns_resolution", "host": host, "ok": False, "error": str(exc)}

    def https_reachability(self, url: str) -> dict[str, Any]:
        """Perform a HEAD/GET request against ``url`` and report reachability."""

        request = urllib.request.Request(url, method="HEAD")
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:  # noqa: S310
                return {
                    "check": "https_reachability",
                    "url": url,
                    "ok": True,
                    "status": response.status,
                }
        except urllib.error.HTTPError as exc:
            return {"check": "https_reachability", "url": url, "ok": True, "status": exc.code}
        except (urllib.error.URLError, ValueError) as exc:
            return {"check": "https_reachability", "url": url, "ok": False, "error": str(exc)}

    def network_available(self, host: str = "www.kaggle.com") -> dict[str, Any]:
        """Return whether basic DNS + HTTPS connectivity exists."""

        dns = self.dns_resolution(host)
        if not dns["ok"]:
            return {"check": "network_available", "ok": False, "detail": dns}
        https = self.https_reachability(f"https://{host}")
        return {"check": "network_available", "ok": bool(https["ok"]), "detail": https}

    def kaggle_authentication(self) -> dict[str, Any]:
        """Report whether Kaggle credentials are resolvable (never their values)."""

        present = has_credentials()
        return {
            "check": "kaggle_authentication",
            "ok": present,
            "source": credential_source(),
            "note": "Credential values are never logged.",
        }

    def dataset_access(self, dataset_id: str) -> dict[str, Any]:
        """Attempt to list the files of ``dataset_id`` to prove access/permission."""

        try:
            from src.data.remote.kaggle_catalog import KaggleCatalog

            files = KaggleCatalog().dataset_files(dataset_id)
            return {
                "check": "dataset_access",
                "dataset_id": dataset_id,
                "ok": bool(files),
                "num_files": len(files),
            }
        except Exception as exc:  # noqa: BLE001 - diagnostic, surface as data
            return {"check": "dataset_access", "dataset_id": dataset_id, "ok": False, "error": str(exc)}

    def remote_file_accessibility(self, url: str) -> dict[str, Any]:
        """Check that a specific remote file is fetchable."""

        return self.https_reachability(url)

    def streaming_capability(self, url: str) -> dict[str, Any]:
        """Report whether ``url`` supports HTTP byte-range streaming."""

        ok = supports_range(url, timeout=self._timeout)
        return {
            "check": "streaming_capability",
            "url": url,
            "ok": ok,
            "supports_range": ok,
            "note": "Absence of Range support does not imply the dataset is unstreamable.",
        }

    # ---- Aggregate ---------------------------------------------------------
    def check_all(
        self,
        *,
        dataset_ids: Optional[list[str]] = None,
        hosts: Optional[list[str]] = None,
        sample_urls: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Run the full suite and return a structured report."""

        hosts = hosts or ["www.kaggle.com"]
        report: dict[str, Any] = {
            "node_context": self._node_context,
            "warning": (
                "Connectivity on this node does not guarantee connectivity on compute nodes; "
                "re-run on the target node."
            ),
            "checks": [],
        }
        for host in hosts:
            report["checks"].append(self.dns_resolution(host))
            report["checks"].append(self.network_available(host))
        report["checks"].append(self.kaggle_authentication())
        for dataset_id in dataset_ids or []:
            report["checks"].append(self.dataset_access(dataset_id))
        for url in sample_urls or []:
            report["checks"].append(self.streaming_capability(url))
        report["ok"] = all(
            check.get("ok", True) for check in report["checks"] if check["check"] != "kaggle_authentication"
        )
        _LOGGER.info("Connectivity report generated on node %s (ok=%s)", self._node_context, report["ok"])
        return report


def connectivity_report(**kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper building a :class:`ConnectivityChecker` and running it."""

    node_context = kwargs.pop("node_context", None)
    timeout = kwargs.pop("timeout", 20.0)
    return ConnectivityChecker(timeout=timeout, node_context=node_context).check_all(**kwargs)
