#!/usr/bin/env python3
"""Build isolated hosts and run reproducible sparse/dense VCK5000 experiments."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time
import zipfile
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('/pub/scratch/gsorrentino/DAIE'))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--device', type=int, default=2)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--repetitions', type=int, default=100)
    ap.add_argument('--warmups', type=int, default=5)
    ap.add_argument('--timeout', type=int, default=60, help='Maximum seconds per test')
    ap.add_argument('--sizes', type=int, nargs='+', default=[512, 1024, 2048, 4096])
    ap.add_argument('--images', type=Path, help='Directory containing the extracted hybrid and Hephaestus archives')
    ap.add_argument('--variant', action='append', help='Run only this image label (repeatable)')
    args = ap.parse_args()
    if not 0 < args.seed < 2**32 or args.repetitions - args.warmups < 2 or args.warmups < 0 or args.timeout <= 0:
        ap.error('Require a nonzero uint32 seed and at least two measured repetitions after warmups >= 0')
    if any(s <= 0 or s > 4096 or s*s % 262144 for s in args.sizes):
        ap.error('Sizes must comprise complete 512x512 blocks, up to 4096x4096')
    root, out = args.root.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    (out/'inputs.h').write_bytes((here/'inputs.h').read_bytes())
    (out/'run.py').write_bytes(Path(__file__).read_bytes())
    if args.images:
        images = args.images.resolve()
        catalog = json.loads((here.parent/'aie1/vck5000/presets.json').read_text())
        variants = []
        for preset, config in catalog.items():
            if config['family'] not in ('hybrid', 'hephaestus'):
                continue
            family = preset if config['family'] == 'hephaestus' else 'hybrid'
            label = 'HEPHAESTUS-'+preset if family != 'hybrid' else preset
            if preset in ('scalar_1plus1', 'scalar-libm') and label not in (args.variant or []):
                continue
            variants.append((label, family, images/config['image']))
    else:
        heph = root/'ablation/fix_single/hephaestus_ablation_runtime/variants'
        variants = [(p.parent.name, 'hybrid', p) for p in sorted((root/'xclbins').glob('1+*/overlay_hw.xclbin'))]
        for name in ['bram', 'uram', 'uram_v2']:
            variants.append(('HEPHAESTUS-'+name, name, heph/name/'overlay_hw.xclbin'))
        with zipfile.ZipFile(root/'xclbins.zip') as archive:
            archived = 'xclbins/1+8-B/overlay_hw.xclbin'
            if archived in archive.namelist():
                p = out/'archived_1plus8-B.xclbin'
                p.write_bytes(archive.read(archived))
                variants.append(('1+8-B', 'hybrid', p))
    if args.variant:
        missing = set(args.variant) - {v[0] for v in variants}
        if missing:
            ap.error('Unknown image labels: '+', '.join(sorted(missing)))
        variants = [v for v in variants if v[0] in args.variant]
    for label, _, image in variants:
        if not image.is_file():
            ap.error(f'Missing {label} image: {image}')
    hosts = {}
    for family in sorted(set(v[1] for v in variants)):
        source = here/'hosts'/(family+'_host.cpp')
        cpp, exe = out/source.name, out/(family+'_host.exe')
        shutil.copyfile(source, cpp)
        xrt = Path(os.environ.get('XILINX_XRT', '/opt/xilinx/xrt'))
        cmd = [os.environ.get('CXX', 'g++'), '-std=c++17', '-Wno-deprecated-declarations',
               '-I'+str(xrt/'include'), '-I'+str(out),
               str(cpp), '-L'+str(xrt/'lib'), '-Wl,-rpath,'+str(xrt/'lib'), '-lxrt_coreutil', '-o', str(exe)]
        with (out/(family+'_build.log')).open('w') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        hosts[family] = exe
    manifest = dict(vars(args), images=str(args.images) if args.images else None)
    manifest.update(root=str(root), output=str(out), generator='xorshift32-low8-v1', sparsity_definition='sparse: identical images; dense: independent pseudorandom images', variants=[], hosts={k:digest(v) for k,v in hosts.items()})
    for label, family, image in variants:
        clock = subprocess.run(['xclbinutil', '--input', str(image), '--info'], capture_output=True, text=True)
        (out/(label+'_xclbin_info.txt')).write_text(clock.stdout+clock.stderr)
        manifest['variants'].append(dict(label=label, family=family, image=str(image), sha256=digest(image)))
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    status = []
    for label, family, image in variants:
        for mode in ['sparse', 'dense']:
            unavailable = False
            for size in args.sizes:
                stem = f'{label}_{mode}_{size}'
                if unavailable:
                    status.append(dict(variant=label, mode=mode, size=size, status='skipped_after_load_failure'))
                    continue
                env = os.environ.copy()
                env.pop('XCL_EMULATION_MODE', None)
                env.update(INPUT_MODE=mode, SEED=str(args.seed), DEVICE_ID=str(args.device), CSV_OUTPUT_DIR=str(out))
                name = stem
                print('START', stem, time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
                with (out/(stem+'.log')).open('w') as log:
                    proc = subprocess.run(['timeout', '--kill-after=10', str(args.timeout), str(hosts[family]), str(size), str(size), str(args.repetitions), name, str(image)], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
                file = out/(stem+'.csv')
                entry = dict(variant=label, mode=mode, size=size, exit_code=proc.returncode, status='failed')
                if proc.returncode == 0 and file.exists():
                    rows = list(csv.DictReader(file.open()))
                    if len(rows) == args.repetitions and [int(r['repetition']) for r in rows] == list(range(args.repetitions)):
                        rows = rows[args.warmups:]
                        entry.update(status='ok', n=len(rows))
                        for col in ['t_upload_ns', 't_kernel_ns', 't_download_ns', 't_total_ns']:
                            values = [float(r[col])/1e6 for r in rows]
                            assert all(math.isfinite(v) and v>=0 for v in values)
                            entry[col.replace('_ns','_mean_ms')] = statistics.mean(values)
                            entry[col.replace('_ns','_std_ms')] = statistics.stdev(values)
                        metadata = re.search(r'^INPUT_METADATA (.+)$', (out/(stem+'.log')).read_text(), re.M)
                        assert metadata
                        entry.update(dict(item.split('=',1) for item in metadata[1].split()))
                        for prefix, key in [('CPU result:', 'mi_cpu'), ('AIE result:', 'mi_hw'), ('Diff:', 'mi_diff')]:
                            match = re.search(r'^'+re.escape(prefix)+r'\s+([^\s]+)', (out/(stem+'.log')).read_text(), re.M)
                            assert match
                            entry[key] = float(match[1])
                        entry['large_mi_error'] = abs(entry['mi_diff']) > 0.1
                if entry['status'] != 'ok' and not file.exists():
                    unavailable = True
                status.append(entry)
                (out/'status.json').write_text(json.dumps(status, indent=2))
                print('END', stem, entry['status'], proc.returncode, flush=True)
    fingerprints = {}
    for item in status:
        if item['status'] != 'ok': continue
        key = item['mode'], item['size']
        value = item['ref_fnv1a64'], item['image_fnv1a64'], item['occupied_joint_bins']
        assert key not in fingerprints or fingerprints[key] == value, 'Inputs differ between variants'
        fingerprints[key] = value
    keys = list(dict.fromkeys(k for item in status for k in item))
    with (out/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(status)
    print('COMPLETE', sum(s['status']=='ok' for s in status), '/', len(status), 'input fingerprints verified', flush=True)


if __name__ == '__main__':
    main()
