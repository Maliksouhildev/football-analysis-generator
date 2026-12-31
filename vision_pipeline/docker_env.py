"""
Cross-session Docker environment helper (`vision_pipeline/docker_env.py`).

Tests default `docker info` once per process; if the Windows named pipe
(`//./pipe/docker_engine`) fails with a permission/pipe error (e.g., Docker Desktop
running in another Windows session with TCP exposed), automatically sets
`DOCKER_HOST=tcp://127.0.0.1:2375` in the returned subprocess environment dict.

Never launches, kills, or restarts Docker Desktop.
"""

from __future__ import annotations

import logging
import os
import subprocess
from typing import Dict, Optional, Sequence

logger = logging.getLogger("vision_pipeline.docker_env")

DEFAULT_DOCKER_TCP_HOST = "tcp://127.0.0.1:2375"

_PROBED: bool = False
_CACHED_DOCKER_HOST: Optional[str] = None

_PIPE_ERROR_MARKERS = (
    "permission denied",
    "access is denied",
    "npipe",
    "docker_engine",
    "cannot find the file specified",
    "error during connect",
)


def reset_docker_env_cache() -> None:
    """Resets the per-process Docker probe cache (for unit tests)."""
    global _PROBED, _CACHED_DOCKER_HOST
    _PROBED = False
    _CACHED_DOCKER_HOST = None


def get_docker_env(
    base_env: Optional[Dict[str, str]] = None,
    tcp_fallback: str = DEFAULT_DOCKER_TCP_HOST,
    force_reprobe: bool = False,
    timeout_sec: float = 5.0,
) -> Dict[str, str]:
    """
    Returns an environment dict suitable for `subprocess.run(["docker", ...], env=get_docker_env())`.
      - Respects any explicitly configured `DOCKER_HOST` in `base_env` / `os.environ`.
      - Probes `docker info` at most once per process; if default named-pipe access fails
        with a permission/pipe error, caches and injects `DOCKER_HOST=tcp://127.0.0.1:2375`.
    """
    global _PROBED, _CACHED_DOCKER_HOST

    env = dict(base_env if base_env is not None else os.environ)
    if str(env.get("DOCKER_HOST") or "").strip():
        return env

    if not _PROBED or force_reprobe:
        _PROBED = True
        _CACHED_DOCKER_HOST = ""
        try:
            res = subprocess.run(
                ["docker", "info"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=float(timeout_sec),
            )
            if res.returncode != 0:
                combined = f"{res.stderr or ''} {res.stdout or ''}".lower()
                if any(marker in combined for marker in _PIPE_ERROR_MARKERS):
                    _CACHED_DOCKER_HOST = str(tcp_fallback)
                    logger.info(
                        "[DockerEnv] Named pipe unavailable; falling back to DOCKER_HOST=%s",
                        _CACHED_DOCKER_HOST,
                    )
        except Exception as exc:
            low = str(exc).lower()
            if any(marker in low for marker in _PIPE_ERROR_MARKERS):
                _CACHED_DOCKER_HOST = str(tcp_fallback)

    if _CACHED_DOCKER_HOST:
        env["DOCKER_HOST"] = _CACHED_DOCKER_HOST
    return env


def run_docker_command(
    args: Sequence[str],
    *,
    timeout: Optional[float] = None,
    check: bool = False,
    capture_output: bool = True,
) -> subprocess.CompletedProcess:
    """Runs `["docker", *args]` with automatic cross-session `DOCKER_HOST` detection."""
    cmd = ["docker", *[str(a) for a in args]]
    return subprocess.run(
        cmd,
        env=get_docker_env(),
        stdout=subprocess.PIPE if capture_output else subprocess.DEVNULL,
        stderr=subprocess.PIPE if capture_output else subprocess.DEVNULL,
        text=True,
        timeout=timeout,
        check=check,
    )
