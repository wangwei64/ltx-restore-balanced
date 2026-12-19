"""LTX full VBench prompt sweep. Each shard owns whole prompt/seed quartets."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import statistics
import time

from runtime import ROOT, GPUContended, Runner, configuration, fingerprint, read, save, sha

METHODS = read(ROOT/'configs/methods.json')
SEEDS = (0, 42, 114514)
SOURCE = ROOT/'data/VBench_full_info.json'
DEFAULT = ROOT/'outputs/full'


def groups():
    if sha(SOURCE) != read(ROOT/'data/vbench_source.json')['file']['sha256']:
        raise ValueError('VBench metadata checksum mismatch')
    rows, by_text = read(SOURCE), {}
    for i, row in enumerate(rows):
        name = row['prompt_en']
        g = by_text.setdefault(name, dict(id=f'vbench_{i:04d}', prompt=name,
                                          dimensions=[], record_indices=[]))
        g['record_indices'].append(i)
        g['dimensions'] = sorted(set(g['dimensions']).union(row['dimension']))
    if (len(rows), len(by_text)) != (946, 944):
        raise ValueError('Expected 946 metadata rows, 944 unique prompts')
    return list(by_text.values())


def jobs(shard=0, shards=1, smoke=False):
    if not 0 <= shard < shards:
        raise ValueError('Use zero-based shard IDs')
    for i, group in enumerate(groups()):
        for j, seed in enumerate(SEEDS):
            index = i * len(SEEDS) + j
            if index % shards != shard or (smoke and index != 0):
                continue
            # Rotate first method across cases to distribute cold-start costs.
            methods = list(METHODS)
            offset = index % len(methods)
            for name in methods[offset:] + methods[:offset]:
                yield dict(group, method=name, seed=seed, sample=j)


def folder(root, job):
    return root/job['method']/job['id']/str(job['seed'])


def protocol(smoke=False):
    prompts = groups()
    count = 1 if smoke else len(prompts)*len(SEEDS)
    source = [*ROOT.glob('*.py'), *ROOT.joinpath('restore').rglob('*.py'),
              *ROOT.joinpath('configs').glob('*.json'), ROOT/'weights/manifest.json']
    return dict(scope='smoke' if smoke else 'full_three_seed', official_records=946,
                unique_prompts=len(prompts), seeds=list(SEEDS), methods=METHODS,
                pairs=count, videos=count*len(METHODS), placement='balanced',
                generation=configuration(), vbench_sha256=sha(SOURCE),
                weights=read(ROOT/'weights/manifest.json'),
                package_sha256=fingerprint({p.relative_to(ROOT).as_posix():sha(p) for p in source
                                             if not p.name.endswith('.local.json')}))


def checked(root, job):
    out = folder(root, job)
    if not (out/'completed.json').is_file():
        return None
    done, run = read(out/'completed.json'), read(out/'run.json')
    req = run['request']
    if (sha(out/'run.json') != done['run_sha256'] or sha(out/'video.mp4') != done['video_sha256']
            or fingerprint(req) != done['request_sha256'] or done['request_sha256'] != run['request_sha256']
            or any(job[k] != run[k] or job[k] != req[k] for k in ('seed','method','prompt'))
            or req['generation'] != configuration() or req['preset'] != METHODS[job['method']]
            or run['placement'] != 'balanced' or not run['exclusive_gpu_timing_verified']
            or not 0 < run['online_seconds'] < float('inf')):
        raise RuntimeError('Protocol or checksum mismatch at '+str(out))
    if job['method'] != 'native':
        pin = read(ROOT/'weights/manifest.json')
        if (run['checkpoint_sha256'] != pin['restorer']['sha256'] or run['warmup'] != 10
                or run['budget'] != req['preset']['beta'] or not run['refresh_events']
                or req['identity']['calibration_sha256'] != pin['calibration_sha256']):
            raise RuntimeError('Restoration mismatch at '+str(out))
    return run, done


def require_full(root):
    saved = read(root/'protocol.json')
    if saved['protocol'] != protocol():
        raise RuntimeError('Different protocol or smoke output')
    return saved


def execute(root, shard, shards, smoke):
    import fcntl
    root.mkdir(exist_ok=True, parents=True)
    header = dict(protocol=protocol(smoke), shards=shards)
    with (root/'.protocol.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root/'protocol.json').exists():
            if read(root/'protocol.json') != header:
                raise RuntimeError('Different protocol/shard count. Choose a separate output directory.')
        else:
            save(root/'protocol.json', header)
            save(root/'prompts.json', groups())
    with (root/f'.shard_{shard}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner = Runner()
        todo = list(jobs(shard, shards, smoke))
        status = root/f'status_{shard}.json'
        for i, job in enumerate(todo):
            save(status, dict(state='running', completed=i, total=len(todo), job=job))
            while True:
                try:
                    run = runner.generate(job['prompt'], job['seed'], job['method'], folder(root,job))
                    break
                except GPUContended as e:
                    save(status, dict(state='waiting_for_gpu', completed=i, job=job, reason=str(e)))
                    time.sleep(30)
            if i % len(METHODS) == 0:
                gpu = run['hardware_gpu_uuid']
            if run['hardware_gpu_uuid'] != gpu:
                raise RuntimeError('A prompt/seed quartet crossed GPUs. Resume on its original GPU.')
            print(i+1, '/', len(todo), job['id'], job['seed'], job['method'],
                  round(run['online_seconds'],3), round(run['peak_gpu_allocated_gib'],3), flush=True)
        if smoke:
            stats = {}
            for job in todo:
                run, _ = checked(root,job)
                stats[job['method']] = dict(online_s=run['online_seconds'],
                    peak_allocated_gib=run['peak_gpu_allocated_gib'], active=run.get('mean_active_ratio'),
                    refresh_events=len(run.get('refresh_events',[])), job_s=run['job_seconds'],
                    output_bytes=sum(p.stat().st_size for p in folder(root,job).iterdir() if p.is_file()))
            stats['full_projection'] = dict(videos=11328,
                generation_gpu_hours=2832*sum(s['job_s'] for s in stats.values())/3600,
                output_gib=2832*sum(s['output_bytes'] for s in stats.values())/2**30)
            save(root/'smoke_summary.json',stats)
            print(json.dumps(stats,indent=2))
        save(status, dict(state='complete', completed=len(todo), total=len(todo)))


def summarize(root, export=False):
    require_full(root)
    results = defaultdict(list)
    hashes, gpus, models = {}, {}, set()
    for job in jobs():
        pair, method = (job['id'],job['seed']), job['method']
        record = checked(root, job)
        if not record:
            continue
        run, done = record
        if gpus.setdefault(pair, run['hardware_gpu_uuid']) != run['hardware_gpu_uuid']:
            raise RuntimeError('Cross-GPU timing for '+str(pair))
        models.add(run['hardware']['gpu_name'])
        results[method].append((run['online_seconds'],run['peak_gpu_allocated_gib'],run['job_seconds']))
        name = job['prompt'] + '-' + str(job['sample']) + '.mp4'
        if '/' in name or '\\' in name or len(name.encode()) > 255:
            raise ValueError('Unsafe filename for '+job['id'])
        hashes[method+'/'+name] = done['video_sha256']
        if export:
            src, dst = folder(root,job)/'video.mp4', root/'videos'/method/name
            dst.parent.mkdir(exist_ok=True,parents=True)
            if dst.exists():
                if not dst.samefile(src):
                    raise ValueError('Foreign file '+str(dst))
            else:
                os.link(src, dst)
    expected = protocol()['videos']
    result = dict(completed=len(hashes), expected=expected, complete=len(hashes)==expected,
                  gpu_models=sorted(models), methods={})
    for m, entries in results.items():
        seconds, peaks, wall = zip(*entries)
        result['methods'][m] = dict(videos=len(entries), online_s=statistics.mean(seconds),
                                    peak_allocated_gib=max(peaks), job_s=statistics.mean(wall))
    if result['complete']:
        for stats in result['methods'].values():
            stats['speedup'] = result['methods']['native']['online_s']/stats['online_s']
    save(root/'timing.json',result)
    print(json.dumps(result,indent=2))
    if export:
        if not result['complete']:
            raise RuntimeError('Incomplete export. Resume generation first.')
        save(root/'videos/receipt.json', dict(protocol=protocol(), files=hashes))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run','summarize','export'])
    p.add_argument('--output',type=Path)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    a = p.parse_args()
    smoke = a.action=='smoke'
    root = a.output or (ROOT/'outputs/smoke' if smoke else DEFAULT)
    if not 0 <= a.shard < a.shards <= 2832 or (smoke and a.shards!=1):
        p.error('Invalid shard count or index')
    if a.action=='plan':
        print(json.dumps(dict(protocol(), shard_videos=sum(1 for _ in jobs(a.shard,a.shards))),indent=2))
    elif a.action in ('run','smoke'):
        execute(root,a.shard,a.shards,smoke)
    else:
        summarize(root,a.action=='export')


if __name__=='__main__':
    main()
