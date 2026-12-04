#!/usr/bin/env python3
"""Prepare one editable VCK5000 project or build its hardware image."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRESETS = json.loads((HERE / "presets.json").read_text())


def prepare(label, output, count):
    preset = PRESETS[label]
    family = preset["family"]
    source = HERE / family
    output.mkdir(parents=True, exist_ok=False)
    if family == "scalar":
        shutil.copytree(source, output, dirs_exist_ok=True)
    else:
        files = json.loads((source / "base.json").read_text())
        files.update(preset["overrides"])
        for name, original in files.items():
            if original:
                target = output / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / original, target)
    settings = preset["settings"].copy()
    if count:
        settings["EVALUATION_COUNT" if family == "scalar" else "DAIE_ACCURACY_EVAL_COUNT"] = count
    commands = ['#!/usr/bin/env bash', 'set -euo pipefail', 'cd -- "$(dirname -- "$0")"']
    if family == "accuracy":
        shutil.copytree(HERE.parents[2] / "AIE_fp32", output / "AIE_fp32")
        commands.append('export DAIE_AIE_FP32_DIR="$PWD/AIE_fp32"')
    flags = " ".join(f"{name}={value}" for name, value in settings.items())
    if family == "scalar":
        function = label.removeprefix("scalar-")
        commands.extend(["make -j1 -C data_movers compile TARGET=hw",
                         f"make -j1 {function} {flags}"])
        image = f"variants/{function}/hw/overlay_hw.xclbin"
    else:
        commands.append(f"make -j1 build_hw TARGET=hw {flags}".rstrip())
        image = "hw/overlay_hw.xclbin"
    script = output / "build.sh"
    script.write_text("\n".join(commands) + "\n")
    script.chmod(0o755)
    return script, output / image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "prepare", "build"))
    parser.add_argument("preset", choices=PRESETS, nargs="?")
    parser.add_argument("output", type=Path, nargs="?", help="New project directory")
    parser.add_argument("--count", type=int, help="FP32 inputs per accuracy launch")
    args = parser.parse_args()
    if args.action == "list":
        for label, preset in PRESETS.items():
            print(label, preset["family"], preset["image"], sep="\t")
        return
    if not args.preset or not args.output:
        parser.error("choose a preset and a new output directory")
    if args.count is not None and (PRESETS[args.preset]["family"] not in ("accuracy", "scalar")
                                   or not 0 < args.count < 2**32 or args.count % 8):
        parser.error("--count requires an accuracy preset and a positive uint32 multiple of eight")
    script, image = prepare(args.preset, args.output.resolve(), args.count)
    if args.action == "build":
        subprocess.run([str(script)], check=True)
        if not image.is_file():
            raise SystemExit(f"Missing expected build output {image}")
    print(image)


if __name__ == "__main__":
    main()
