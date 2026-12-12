"""
Zero-dependency repository integrity tests (runs on bare Python >= 3.11 stdlib):
  - Version consistency between pyproject.toml and photon_r9700/__init__.py
  - Python syntax check (py_compile) across all modules, benchmarks, scripts, and tests
  - Shell syntax check (bash -n) across all scripts/*.sh and native/**/*.sh + --help on all launchers
  - Radiance YAML configuration structure & placeholder hygiene across configs/*.yaml
  - Zero compiled binaries (.so/.o/.a) and strict 0-PII invariant across tracked/untracked files
"""
from pathlib import Path
import py_compile
import re
import subprocess
import tomllib
import unittest

ROOT = Path(__file__).resolve().parent.parent


class TestRepoIntegrity(unittest.TestCase):
    def test_version_consistency(self):
        with (ROOT / "pyproject.toml").open("rb") as fh:
            meta = tomllib.load(fh)
        pkg_ver = meta["project"]["version"]
        init_txt = (ROOT / "photon_r9700" / "__init__.py").read_text(encoding="utf-8")
        m = re.search(r'__version__\s*=\s*"([^"]+)"', init_txt)
        self.assertIsNotNone(m, "__version__ missing in photon_r9700/__init__.py")
        self.assertEqual(pkg_ver, m.group(1))
        self.assertEqual(meta["project"]["scripts"].get("photon-proxy"), "photon_r9700.proxy:main")

    def test_python_files_compile(self):
        py_files = sorted(
            p for p in ROOT.rglob("*.py")
            if ".git" not in p.parts and ".venv" not in p.parts
        )
        self.assertGreaterEqual(len(py_files), 12)
        for p in py_files:
            py_compile.compile(str(p), doraise=True)

    def test_shell_scripts_syntax_and_help(self):
        sh_files = sorted(
            p for p in ROOT.rglob("*.sh")
            if ".git" not in p.parts and ".venv" not in p.parts
        )
        self.assertGreaterEqual(len(sh_files), 10)
        for p in sh_files:
            proc = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"bash -n failed on {p}: {proc.stderr}")

        launchers = sorted((ROOT / "scripts").glob("start_*.sh"))
        self.assertEqual(len(launchers), 8)
        for p in launchers:
            proc = subprocess.run(["bash", str(p), "--help"], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"--help failed on {p}: {proc.stderr}")
            self.assertIn("Usage:", proc.stdout)

    def test_yaml_configs_structure(self):
        cfg_files = sorted((ROOT / "configs").glob("*.yaml"))
        self.assertEqual(len(cfg_files), 10)
        required_keys = (
            "server:",
            "host:",
            "port:",
            "memory:",
            "models:",
            "model: /path/to/",
            "tp:",
            "kv-cache-dtype:",
            "max-model-len:",
            "max-num-batched-tokens:",
            "prefill-span: 2",
            "prefill-span-pass: step",
            "prefill-span-min: 0",
        )
        for cfg in cfg_files:
            txt = cfg.read_text(encoding="utf-8")
            for k in required_keys:
                self.assertIn(k, txt, f"{cfg.name} missing required setting '{k}'")
            if "tp: 2" in txt:
                self.assertIn("tp-wire: exact", txt, f"{cfg.name} (tp: 2) missing 'tp-wire: exact'")

    def test_zero_binaries_and_zero_pii(self):
        files = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=str(ROOT),
            text=True,
        ).splitlines()
        self.assertGreater(len(files), 50)

        forbidden_exts = {".so", ".o", ".a", ".dylib"}
        bad_patterns = [
            r"/home/[a-zA-Z0-9_-]+",
            r"/Users/[a-zA-Z0-9_-]+",
            r"/mnt/hdd",
            r"(?i)\bllmpc\b",
            r"(?i)\brivroot\b",
            r"(?i)\btaichi\b",
            r"\bStrata\b",
            r"\bComfyUI\b",
            r"(?i)(?<!github\.com/)\bwana\b",
            r"192\.168\.\d+\.\d+",
            r"100\.\d+\.\d+\.\d+",
        ]

        for rel in files:
            if rel.startswith("tests/test_repo_integrity.py"):
                continue
            p = ROOT / rel
            if not p.is_file():
                continue
            self.assertNotIn(p.suffix, forbidden_exts, f"Binary artifact present in repo: {rel}")
            self.assertNotEqual(p.name, ".env.local", ".env.local must remain git-ignored")
            if p.suffix in {".png", ".jpg", ".jpeg", ".pdf"}:
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            for pat in bad_patterns:
                m = re.search(pat, txt)
                self.assertIsNone(m, f"PII pattern '{pat}' matched in {rel}: {m.group(0) if m else ''}")


if __name__ == "__main__":
    unittest.main()
