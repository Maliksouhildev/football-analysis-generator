"""
Unit tests for V5 production routing, cross-session Docker, and security/path hygiene:
  1. `src/api_server.py` defaults `engine` to `'v13'` (keeping `'legacy'` only when explicitly requested)
     and `workflows/workflow.ts` explicitly sends `engine: "v13"`.
  2. `vision_pipeline/docker_env.py` (`get_docker_env`) probes `docker info` once per process and
     automatically sets `DOCKER_HOST=tcp://127.0.0.1:2375` on Windows named-pipe permission errors.
  3. `src/update_n8n_config.js` contains zero hardcoded JWTs (`eyJ...`) and fails fast when
     `N8N_API_KEY` is unset.
  4. Zero hardcoded personal Windows paths (`C:\\Users\\mlkme`, `C:\\Users\\Yacine`,
     `C:\\Users\\mehdi`, `F:\\DockerRenders`) in `vision_pipeline/*.py` or `src/api_server.py`.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from unittest import mock

from vision_pipeline.docker_env import (
    DEFAULT_DOCKER_TCP_HOST,
    get_docker_env,
    reset_docker_env_cache,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestV5ProductionHygiene(unittest.TestCase):
    def setUp(self) -> None:
        reset_docker_env_cache()

    def tearDown(self) -> None:
        reset_docker_env_cache()

    def test_1_api_server_and_n8n_workflow_default_to_v13(self) -> None:
        api_src = (REPO_ROOT / "src" / "api_server.py").read_text(encoding="utf-8")
        self.assertIn('DEFAULT_ENGINE_MODE = "v13"', api_src)
        self.assertNotIn('data.get("engine", "legacy")', api_src)

        # Verify resolve_engine_mode logic directly without instantiating Flask/DB side effects
        ns: dict = {}
        exec(
            'DEFAULT_ENGINE_MODE = "v13"\n'
            + re.search(r"def resolve_engine_mode\(.*?\n(?:\s+.*\n)+", api_src).group(0),
            ns,
        )
        resolve_fn = ns["resolve_engine_mode"]
        self.assertEqual(resolve_fn({}), "v13")
        self.assertEqual(resolve_fn({"engine": ""}), "v13")
        self.assertEqual(resolve_fn({"engine": "v13"}), "v13")
        self.assertEqual(resolve_fn({"engine": "legacy"}), "legacy")

        wf_src = (REPO_ROOT / "workflows" / "workflow.ts").read_text(encoding="utf-8")
        self.assertIn('engine: "v13"', wf_src)

    def test_2_docker_env_auto_falls_back_to_tcp_2375_on_pipe_permission_denied(self) -> None:
        # (a) Permission denied on npipe -> sets DOCKER_HOST=tcp://127.0.0.1:2375 and caches once per process
        fake_fail = subprocess.CompletedProcess(
            args=["docker", "info"],
            returncode=1,
            stdout="",
            stderr="permission denied while trying to connect to the docker API at npipe:////./pipe/docker_engine",
        )
        with mock.patch("vision_pipeline.docker_env.subprocess.run", return_value=fake_fail) as m_run:
            env1 = get_docker_env(base_env={"PATH": os.environ.get("PATH", "")})
            self.assertEqual(env1.get("DOCKER_HOST"), DEFAULT_DOCKER_TCP_HOST)
            env2 = get_docker_env(base_env={"PATH": os.environ.get("PATH", "")})
            self.assertEqual(env2.get("DOCKER_HOST"), DEFAULT_DOCKER_TCP_HOST)
            # Probed strictly once per process!
            self.assertEqual(m_run.call_count, 1)

        # (b) Explicit DOCKER_HOST is respected without probing
        reset_docker_env_cache()
        with mock.patch("vision_pipeline.docker_env.subprocess.run") as m_run2:
            env_custom = get_docker_env(base_env={"DOCKER_HOST": "tcp://10.0.0.5:2375"})
            self.assertEqual(env_custom["DOCKER_HOST"], "tcp://10.0.0.5:2375")
            self.assertEqual(m_run2.call_count, 0)

        # (c) Healthy default docker info -> leaves DOCKER_HOST unset
        reset_docker_env_cache()
        fake_ok = subprocess.CompletedProcess(args=["docker", "info"], returncode=0, stdout="Server Version: 29", stderr="")
        with mock.patch("vision_pipeline.docker_env.subprocess.run", return_value=fake_ok):
            env_ok = get_docker_env(base_env={"PATH": os.environ.get("PATH", "")})
            self.assertNotIn("DOCKER_HOST", env_ok)

    def test_3_update_n8n_config_has_no_hardcoded_jwt_and_fails_fast_without_env(self) -> None:
        js_path = REPO_ROOT / "src" / "update_n8n_config.js"
        js_src = js_path.read_text(encoding="utf-8")
        # Zero hardcoded JWTs anywhere in file
        self.assertIsNone(re.search(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}", js_src))
        self.assertIn("process.env.N8N_API_KEY", js_src)

        node_bin = shutil.which("node")
        if node_bin:
            clean_env = {k: v for k, v in os.environ.items() if k != "N8N_API_KEY"}
            res = subprocess.run(
                [node_bin, str(js_path)],
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("N8N_API_KEY", res.stderr)

    def test_4_no_hardcoded_personal_windows_paths_in_vision_pipeline_or_api_server(self) -> None:
        forbidden = re.compile(
            r"C:\\Users\\(?:mlkme|Yacine|mehdi)|F:(?:\\|/)DockerRenders",
            re.IGNORECASE,
        )
        targets = list((REPO_ROOT / "vision_pipeline").glob("*.py")) + [REPO_ROOT / "src" / "api_server.py"]
        hits = []
        for p in targets:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for m in forbidden.finditer(txt):
                hits.append(f"{p.relative_to(REPO_ROOT)}: {m.group(0)}")
        self.assertEqual(hits, [], f"Found forbidden hardcoded personal paths: {hits}")


if __name__ == "__main__":
    unittest.main()
