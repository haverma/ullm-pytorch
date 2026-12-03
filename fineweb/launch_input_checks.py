"""Client-side launcher: bounded 16-rank input checks and automatic firewall cleanup.

Addresses are runtime arguments only. Bulk token artifacts never pass this client.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shlex
import subprocess
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node-a', required=True)
    p.add_argument('--node-b', required=True)
    p.add_argument('--manifest', required=True, help='Identical absolute manifest path on both nodes')
    p.add_argument('--output', type=Path, required=True, help='Local ignored run directory')
    p.add_argument('--tag', required=True)
    p.add_argument('--integration-only', action='store_true')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--prefetch', type=int, default=2)
    p.add_argument('--batches', type=int, default=64)
    p.add_argument('--local-batch', type=int, default=8)
    a = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', a.tag):
        p.error('tag must contain 1–80 letters, digits, underscores or hyphens')
    a.output.mkdir(parents=True, exist_ok=True)
    nodes = [('node-a', a.node_a), ('node-b', a.node_b)]
    comment = 'ullm-fineweb-ex1-' + a.tag
    log = a.output / 'activity.log'
    def ssh(host, command, check=True):
        with log.open('a') as f:
            f.write(f'$ ssh {host} {command}\n')
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host, command],
                                text=True, capture_output=True, timeout=90)
        with log.open('a') as f:
            f.write(result.stdout + result.stderr + f'\nexit={result.returncode}\n')
        if check and result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
        return result
    private = []
    for label, host in nodes:
        value = ssh(host, 'ip -4 -j address show dev eth0').stdout
        private.append(next(v['local'] for item in json.loads(value) for v in item['addr_info'] if v['family'] == 'inet'))
        topo = ssh(host, 'nvidia-smi topo -m; lscpu; rdma link show; nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader').stdout
        (a.output / f'{label}-topology.log').write_text(topo)
    rules, before = [], {}
    if len(set(private)) != 2:
        raise ValueError('Two distinct nodes are required')
    try:
        for index, (label, host) in enumerate(nodes):
            before[label] = ssh(host, 'sudo -n iptables-save').stdout
            rule = shlex.join(['INPUT', '-s', private[1-index] + '/32', '-p', 'tcp', '--dport', '1024:65535',
                              '-m', 'comment', '--comment', comment, '-j', 'ACCEPT'])
            exists = ssh(host, 'sudo -n iptables -C ' + rule, check=False)
            if exists.returncode == 0:
                raise RuntimeError('Rule already exists; use a fresh tag')
            ssh(host, 'sudo -n iptables -I INPUT 1 ' + rule.removeprefix('INPUT '))
            rules.append((label, host, rule))
        cases = [('train-integration', None)] if a.integration_only else [('advise-cold', 'advise-cold'), ('warm', 'warm')]
        for case, cache_mode in cases:
            jobs = []
            for index, (label, host) in enumerate(nodes):
                remote_output = '/mnt/ullm-data/checks/fineweb-exercise-1/' + a.tag + '/' + case
                args = ['/mnt/ullm-data/cache/fineweb-venv/bin/python', '-m', 'torch.distributed.run',
                        '--nnodes=2', '--nproc_per_node=8', f'--node_rank={index}',
                        '--master_addr=' + private[0], '--master_port=29526', '-m']
                if cache_mode:
                    args += ['fineweb.benchmark_input', '--manifest', a.manifest, '--output', remote_output,
                             '--cache-mode', cache_mode, '--local-batch', str(a.local_batch),
                             '--batches', str(a.batches), '--warmup', '8',
                             '--workers', str(a.workers), '--prefetch', str(a.prefetch)]
                else:
                    args += ['fineweb.train', '--manifest', a.manifest, '--run-dir', remote_output,
                             '--steps', '4', '--eval-interval', '2', '--eval-batches', '2',
                             '--embed-dim', '96', '--n-heads', '4', '--n-layers', '2', '--bf16']
                command = ('cd /home/ubuntu/ullm-pytorch && '
                           'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '
                           'NCCL_SOCKET_IFNAME=eth0 GLOO_SOCKET_IFNAME=eth0 ' + shlex.join(args))
                handle = (a.output / f'{label}-{case}.log').open('w')
                with log.open('a') as f:
                    f.write(f'$ ssh {host} {command}\n')
                job = subprocess.Popen(['ssh', host, command], stdout=handle, stderr=subprocess.STDOUT)
                jobs.append((label, host, job, handle, remote_output))
            try:
                for label, host, job, handle, remote_output in jobs:
                    rc = job.wait(timeout=300)
                    if rc:
                        raise RuntimeError(f'{label} {case} failed with exit {rc}; inspect its log')
            finally:
                for label, host, job, handle, remote_output in jobs:
                    if job.poll() is None:
                        # Terminate only this exact launch; torchrun handles its worker group.
                        ssh(host, 'pkill -TERM -f ' + shlex.quote('torch.distributed.run.*' + remote_output), check=False)
                        job.terminate()
                    handle.close()
            for label, host, job, handle, remote_output in jobs:
                subprocess.run(['scp', '-rq', host + ':' + remote_output, str(a.output / f'{label}-{case}')], check=True)
            print(json.dumps(dict(case=case, status='passed', world_size=16)), flush=True)
    finally:
        cleanup_errors = []
        for label, host, rule in reversed(rules):
            try:
                ssh(host, 'sudo -n iptables -D ' + rule)
                after = ssh(host, 'sudo -n iptables-save').stdout
                # Ignore generated timestamps AND live chain packet/byte counters.
                normalize = lambda s: '\n'.join(re.sub(r'\[\d+:\d+\]', '[COUNTERS]', line)
                                               for line in s.splitlines() if not line.startswith('#'))
                result = dict(temporary_rule_removed=True, original_rules_restored=normalize(before[label]) == normalize(after))
                (a.output / f'{label}-firewall-cleanup.json').write_text(json.dumps(result, indent=2) + '\n')
                if not result['original_rules_restored']:
                    cleanup_errors.append(label + ': unexpected rule change')
            except Exception as error:
                cleanup_errors.append(label + ': ' + str(error))
        if cleanup_errors:
            raise RuntimeError('Firewall cleanup needs attention: ' + '; '.join(cleanup_errors))


if __name__ == '__main__':
    main()
