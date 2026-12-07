"""Defaults that matter once the repository is public: nothing listens beyond localhost."""

import subprocess
import sys


def test_demo_and_fleet_bind_the_api_to_loopback():
    for cmd in (["fleet", "--help"], ["demo", "--help"], ["--help"]):
        out = subprocess.run(
            [sys.executable, "-m", "openfleet.cli", *cmd],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "127.0.0.1" in out.stdout
