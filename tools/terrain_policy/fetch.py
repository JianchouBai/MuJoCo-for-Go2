#!/usr/bin/env python3
"""Prepare the optional Go2 RL Lab ONNX policy and its original export configuration."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_assets import matches_digest, validate_destination, verify_assets


REVISION = 'd1f19f0a486e171c327d8c3da2d31dba294e6586'
RUN = 'go2_rl_lab/2026-10-13_15-35-09_mixed1.3.2resume_82.5k_0.6929'
BASE_URL = f'https://huggingface.co/wty-yy/go2_rl_gym_data/resolve/{REVISION}/{RUN}/exported'
ASSETS = {
    'policy.onnx': (6_442_642, '6ad8e4672301be9d2e3c610b2c9a79cf2833993fd0a6b253622e96faab1a8f95'),
    'config.yaml': (77_869, 'c811883b5f96cde90fdc330df7d474d37b1540bbfefe19ba733c95f60c7e5474'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=ROOT / '.assets/go2_rl_lab')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify-only', action='store_true')
    mode.add_argument('--source', type=Path, help='offline directory containing the two exported files')
    args = parser.parse_args()
    digests = {name: digest for name, (_, digest) in ASSETS.items()}
    dest = args.destination
    try:
        validate_destination(digests, dest)
        if not args.verify_only:
            dest.mkdir(parents=True, exist_ok=True)
            with ExitStack() as cleanup:
                for name, (size, digest) in ASSETS.items():
                    target = dest / name
                    if matches_digest(target, digest):
                        continue
                    with NamedTemporaryFile(dir=dest, prefix=f'.{name}.', delete=False) as out:
                        partial = Path(out.name)
                        cleanup.callback(partial.unlink, missing_ok=True)
                        source = ((args.source / name).open('rb') if args.source else
                                  urlopen(f'{BASE_URL}/{name}?download=true', timeout=45))
                        with source:
                            shutil.copyfileobj(source, out)
                    if partial.stat().st_size != size or not matches_digest(partial, digest):
                        raise ValueError(f'invalid size or SHA256 for {name}')
                    partial.replace(target)
        verify_assets(digests, dest)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    print(f'Verified Go2 RL Lab ONNX and export configuration in {dest}')


if __name__ == '__main__':
    main()
