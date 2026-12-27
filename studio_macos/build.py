"""Build a local Mac companion for an existing Nutus Python environment."""

import argparse
import json
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--app", type=Path, default=Path("Nutus Studio.app"))
    cli.add_argument("--out", type=Path, default=Path("nutus-results"))
    cli.add_argument(
        "--demo", type=Path, help="Optional trusted local Studio run folder"
    )
    cli.add_argument("--icon", type=Path, help="Optional custom .icns icon")
    args = cli.parse_args()
    if sys.platform != "darwin":
        cli.error(
            "Use macOS with Xcode Command Line Tools, or run python nutus.py studio."
        )
    target = args.app.resolve()
    if target.exists() or target.suffix != ".app":
        cli.error("Choose a new .app path.")
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "nutus.py"), "studio", "--help"], check=True
    )
    mac = target / "Contents/MacOS"
    resources = target / "Contents/Resources"
    source = resources / "Nutus"
    mac.mkdir(parents=True)
    (source / "docs/assets").mkdir(parents=True)
    (source / "examples").mkdir()
    for name in ("src", "models", "studio_assets"):
        shutil.copytree(
            ROOT / name,
            source / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for file in [
        *ROOT.glob("*.py"),
        ROOT / "LICENSE",
        ROOT / "examples/read_reuse.py",
        ROOT / "docs/assets/logo-light.svg",
    ]:
        shutil.copyfile(file, source / file.relative_to(ROOT))
    config = {"python": sys.executable, "output": str(args.out.resolve())}
    if args.demo:
        config["demo"] = str(args.demo.resolve())
    (resources / "local.json").write_text(json.dumps(config), encoding="utf-8")
    info = dict(
        CFBundleIdentifier="local.ethereaty.nutus.studio",
        CFBundleExecutable="NutusStudio",
        CFBundleName="Nutus Studio",
        CFBundlePackageType="APPL",
        CFBundleVersion="1",
        CFBundleShortVersionString="0.1",
        NSHighResolutionCapable=True,
        NSAppTransportSecurity={"NSAllowsLocalNetworking": True},
    )
    if args.icon:
        shutil.copyfile(args.icon, resources / "Nutus.icns")
        info["CFBundleIconFile"] = "Nutus.icns"
    (target / "Contents/Info.plist").write_bytes(plistlib.dumps(info))
    subprocess.run(
        [
            "swiftc",
            "-swift-version",
            "5",
            str(ROOT / "studio_macos/main.swift"),
            "-o",
            str(mac / "NutusStudio"),
        ],
        check=True,
    )
    subprocess.run(["codesign", "--force", "--sign", "-", str(target)], check=True)
    print(target)


if __name__ == "__main__":
    build()
