"""Node B checks each mirrored source before marking a snapshot ready locally."""
import argparse
from pathlib import Path
import time

from .manifest import atomic_json, load, read_snapshot
from .verify import verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--authorized-key-tag', help='Remove this one temporary rsync authorization after completion')
    a = p.parse_args()
    verified, manifests = set(), set()
    while True:
        # Digest filenames are not chronological: do not regress readiness when
        # several snapshots arrive before this watcher wakes up.
        paths = sorted((a.root / 'manifests').glob('*.json'), key=lambda p: len(load(p)['sources']))
        for path in paths:
            if path.name in manifests:
                continue
            snapshot = read_snapshot(path)
            new = {r['source_index'] for r in snapshot['sources']} - verified
            if new:
                verify(path, only_sources=new)
                verified.update(new)
            manifests.add(path.name)
            atomic_json(a.root / 'status/replica-verified.json', dict(
                manifest_id=snapshot['manifest_id'], source_count=len(snapshot['sources']),
                complete=snapshot['complete'], side='mirror-node', verified_sha256=True))
            if snapshot['complete']:
                if a.authorized_key_tag:
                    if not a.authorized_key_tag.startswith('ullm-fineweb-'):
                        raise ValueError('Unexpected temporary key tag')
                    authorized = Path.home() / '.ssh/authorized_keys'
                    lines = authorized.read_text().splitlines(keepends=True)
                    keep = [line for line in lines if not line.rstrip().endswith(' ' + a.authorized_key_tag)]
                    authorized.write_text(''.join(keep))
                return
        time.sleep(30)


if __name__ == '__main__':
    main()
