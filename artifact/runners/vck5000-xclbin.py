#!/usr/bin/env python3
"""Inspect the prebuilt VCK5000 images with XRT's offline xclbinutil."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

ARTIFACT = Path(__file__).resolve().parents[1]
CATALOG = ARTIFACT / "source/experiments/aie1/vck5000/presets.json"
REPORTS = ARTIFACT / "evidence/vck5000-utilization"
SECTIONS = {
    "CLOCK_FREQ_TOPOLOGY": "JSON",
    "MEM_TOPOLOGY": "JSON",
    "CONNECTIVITY": "JSON",
    "SYSTEM_METADATA": "RAW",
    "AIE_METADATA": "JSON",
}
RESOURCES = ("REG", "LUT", "BRAM", "URAM", "DSP")
VIVADO_ROWS = {
    "Registers": "REG",
    "CLB LUTs": "LUT",
    "Block RAM Tile": "BRAM",
    "URAM": "URAM",
    "DSP Slices": "DSP",
    "AI Engines": "AIE",
}


def sha256(path):
    contents = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            contents.update(chunk)
    return contents.hexdigest()


def dump_image(tool, image, output):
    output.mkdir()
    command = [tool, "--input", str(image)]
    info = subprocess.check_output([*command, "--info"], text=True)
    (output / "info.txt").write_text(info)
    sections = re.search(r"^\s*Sections:[ \t]*(.*?)(?=^=)", info, re.M | re.S)
    if not sections:
        raise ValueError(f"Could not read section list for {image}")
    present = set(re.findall(r"[A-Z][A-Z_]+", sections[1]))
    dumps = {}
    for section, fmt in SECTIONS.items():
        if section in present:
            path = output / f"{section}.json"
            command.extend(["--dump-section", f"{section}:{fmt}:{path}"])
            dumps[section] = path
    if dumps:
        result = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT)
        (output / "dump.log").write_text(result)
    return info, {key: json.loads(path.read_bytes().rstrip(b"\0")) for key, path in dumps.items()}


def inspect(image, output, tool):
    info, dumps = dump_image(tool, image, output)
    clocks = dumps.get("CLOCK_FREQ_TOPOLOGY", {}).get("clock_freq_topology", {})
    clock_values = {c["m_name"]: c["m_freq_Mhz"] for c in clocks.get("m_clock_freq", [])}
    mem = dumps.get("MEM_TOPOLOGY", {}).get("mem_topology", {})
    banks = mem.get("m_mem_data", [])
    aie = dumps.get("AIE_METADATA", {}).get("aie_metadata", {})
    coordinates = set()
    for graph in aie.get("graphs", {}).values():
        columns, rows = graph["core_columns"], graph["core_rows"]
        if len(columns) != len(rows):
            raise ValueError(f"Unequal AIE coordinate arrays in {image}")
        coordinates.update(zip(map(int, columns), map(int, rows)))
    system = dumps.get("SYSTEM_METADATA", {}).get("system_diagram_metadata", {})
    units = []
    for region in system.get("xclbin", {}).get("user_regions", []):
        for unit in region.get("compute_units", []):
            routed = next((r for r in unit.get("actual_resources", [])
                           if r["design_state"] == "routed"), {})
            if routed:
                units.append([unit["cu_name"], *[routed.get(resource, "") for resource in RESOURCES]])
    uuid = re.search(r"UUID \(xclbin\):\s*(\S+)", info)
    if not uuid:
        raise ValueError(f"Could not read xclbin UUID for {image}")
    pl_clock = re.search(
        r"Name:\s+_bd_top_blp_s_aclk_kernel_00[^\n]*\n"
        r"(?:(?!\s*Name:)[^\n]*\n)*?[^\n]*Achieved Freq:\s+([\d.]+) MHz",
        info,
    )
    return (
        [uuid[1], clock_values.get("DATA_CLK", ""), clock_values.get("KERNEL_CLK", ""),
         pl_clock[1] if pl_clock else "", len(coordinates),
         " ".join(b["m_tag"] for b in banks if int(b["m_used"])), len(units)],
        [[i, b["m_tag"], b["m_type"], b["m_used"], b.get("m_base_address", ""),
          b.get("m_sizeKB", "")] for i, b in enumerate(banks)],
        sorted(coordinates),
        units,
    )


def vivado_utilization(report):
    values = {}
    for line in report.read_text().splitlines():
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            resource = VIVADO_ROWS.get(cells[0])
            if resource and resource not in values and len(cells) == 6:
                used, _, _, available, percent = cells[1:]
                values[resource] = (used, available, percent)
    if set(values) != set(VIVADO_ROWS.values()):
        raise ValueError(f"Missing Vivado utilization rows in {report}")
    return values


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="extracted VCK5000 runtime")
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--xclbinutil", default="xclbinutil")
    parser.add_argument("--variant", action="append", help="preset name, repeatable")
    args = parser.parse_args()

    catalog = json.loads(CATALOG.read_text())
    selected = list(dict.fromkeys(args.variant)) if args.variant else list(catalog)
    for preset in selected:
        if preset not in catalog:
            parser.error(f"Unknown preset: {preset}")
        if not (args.images / catalog[preset]["image"]).is_file():
            parser.error(f"Missing image for {preset}: {catalog[preset]['image']}")

    associations = {}
    if (REPORTS / "manifest.csv").exists():
        with (REPORTS / "manifest.csv").open(newline="") as stream:
            associations = {r["preset"]: r for r in csv.DictReader(stream)}

    args.output.mkdir()
    images, banks, tiles, units, utilization = [], [], [], [], []
    for preset in selected:
        info = catalog[preset]
        image = args.images / info["image"]
        digest = sha256(image)
        try:
            summary, image_banks, image_tiles, image_units = inspect(
                image, args.output / preset, args.xclbinutil)
        except subprocess.CalledProcessError as error:
            parser.exit(1, f"{preset}: xclbinutil failed\n{error.output or ''}")
        images.append([preset, info["family"], info["image"], digest, *summary])
        banks.extend([preset, *row] for row in image_banks)
        tiles.extend([preset, *row] for row in image_tiles)
        units.extend([preset, *row] for row in image_units)
        report = associations.get(preset)
        if report and digest == report["xclbin_sha256"]:
            values = vivado_utilization(REPORTS / report["report"])
            utilization.extend([preset, resource, *values[resource]] for resource in (*RESOURCES, "AIE"))

    write_csv(args.output / "images.csv",
              ["preset", "family", "image", "sha256", "uuid", "data_clk_mhz", "kernel_clk_mhz",
               "achieved_pl_mhz", "aie_compute_tiles", "used_memory_banks",
               "cus_with_routed_resources"], images)
    write_csv(args.output / "memory-banks.csv",
              ["preset", "index", "tag", "type", "used", "base_address", "size_kib"], banks)
    write_csv(args.output / "aie-tiles.csv", ["preset", "column", "metadata_row"], tiles)
    write_csv(args.output / "compute-unit-resources.csv", ["preset", "compute_unit", *RESOURCES], units)
    write_csv(args.output / "vivado-utilization.csv",
              ["preset", "resource", "used", "available", "percent"], utilization)


if __name__ == "__main__":
    main()
