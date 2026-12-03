"""Mirror published source directories using a path-restricted rsync SSH key.

Run on node A. Source workers publish by directory rename outside rsync's tree.
No deletion, no in-place writes, and no raw-data transfer through the laptop.
"""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import time

from .manifest import atomic_json, load, read_snapshot
from .merge import merge
from .verify import verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--peer', required=True, help='SSH peer configured with rrsync rooted at this build')
    p.add_argument('--identity', type=Path, required=True)
    p.add_argument('--known-hosts', type=Path, required=True)
    p.add_argument('--watch', action='store_true')
    p.add_argument('--remove-key-on-complete', action='store_true')
    a = p.parse_args()
    ssh = shlex.join(['ssh', '-i', str(a.identity), '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
                      '-o', 'ConnectTimeout=15', '-o', 'StrictHostKeyChecking=yes',
                      '-o', f'UserKnownHostsFile={a.known_hosts}'])
    def sync(source, destination):
        command = ['rsync', '-rt', '--ignore-existing', '--timeout=180', '-e', ssh, source, destination]
        print(json.dumps(dict(event='rsync', source=source, destination=destination)), flush=True)
        subprocess.run(command, check=True)
    verified = set()
    last_id = None
    failures = 0
    while True:
        try:
            (a.root / 'sources').mkdir(exist_ok=True)
            if shutil.disk_usage(a.root).free < 100 * 10**9:
                raise RuntimeError('Less than 100 GB free; replication stopped')
            sync(a.peer + ':sources/', str(a.root / 'sources') + '/')
            if not list((a.root / 'sources').glob('*/complete.json')):
                if not a.watch:
                    return
                time.sleep(30)
                continue
            manifest = merge(a.root, verify=False)
            snapshot = read_snapshot(manifest)
            new = {r['source_index'] for r in snapshot['sources']} - verified
            if new:
                verify(manifest, only_sources=new)
                verified.update(new)
            if snapshot['manifest_id'] != last_id:
                # Source artifacts arrive before any manifest that references them.
                sync(str(a.root / 'sources') + '/', a.peer + ':sources/')
                sync(str(manifest), a.peer + ':manifests/')
                atomic_json(a.root / 'status/replica-verified.json', dict(
                    manifest_id=snapshot['manifest_id'], source_count=len(verified),
                    complete=snapshot['complete'], side='canonical-node', verified_sha256=True))
                last_id = snapshot['manifest_id']
            print(json.dumps(dict(event='snapshot', manifest_id=last_id,
                                  sources=len(verified), expected=snapshot['expected_sources'])), flush=True)
            failures = 0
            if snapshot['complete'] or not a.watch:
                if snapshot['complete'] and a.remove_key_on_complete:
                    a.identity.unlink()
                    a.identity.with_suffix(a.identity.suffix + '.pub').unlink(missing_ok=True)
                return
            time.sleep(30)
        except (subprocess.CalledProcessError, OSError) as error:
            failures += 1
            print(json.dumps(dict(event='replication_error', failures=failures, error=str(error))), flush=True)
            if failures >= 5:
                raise
            time.sleep(min(30, failures * 5))


if __name__ == '__main__':
    main()
