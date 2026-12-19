"""Paired, all-frame fidelity. Run after generation, separately from timing."""
import argparse
import math
from pathlib import Path
import numpy as np
import av
import torch
import torch.nn.functional as F
from benchmark import METHODS, DEFAULT, checked, folder, jobs, require_full
from runtime import save,read

def load(p):
    with av.open(str(p)) as a:
        stream=a.streams.video[0]
        assert float(stream.average_rate)==30
        frames=np.stack([f.to_ndarray(format='rgb24') for f in a.decode(video=0)])
    assert frames.shape==(121,704,1216,3)
    return frames
def ssim(x,y):
    mean=lambda z:F.avg_pool2d(z,7,1)
    ux,uy=mean(x),mean(y)
    vx=(mean(x*x)-ux*ux)*(49/48)
    vy=(mean(y*y)-uy*uy)*(49/48)
    cov=(mean(x*y)-ux*uy)*(49/48)
    return (((2*ux*uy+.01**2)*(2*cov+.03**2))/((ux*ux+uy*uy+.01**2)*(vx+vy+.03**2))).mean((1,2,3))
@torch.inference_mode()
def score(a,b,lp):
    scores={k:[] for k in ['ssim','lpips','psnr']}
    for i in range(0,len(a),4):
        xs=[torch.from_numpy(v[i:i+4].copy()).cuda().permute(0,3,1,2).float()/255 for v in (a,b)]
        imgs=[F.interpolate(x,size=(480,832),mode='area').double() for x in xs]
        scores['ssim'].extend(ssim(*imgs).cpu().tolist())
        sm=[F.interpolate(x,size=(240,416),mode='area')*2-1 for x in xs]
        scores['lpips'].extend(lp(*sm).flatten().cpu().tolist())
        for x,y in zip(a[i:i+4],b[i:i+4]):
            mse=float(np.mean(((x.astype(np.float32)-y.astype(np.float32))/255.)**2))
            scores['psnr'].append(-10*math.log10(max(mse,1e-12)))
    assert all(len(s)==121 and all(map(math.isfinite,s)) for s in scores.values())
    return scores

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    root = parser.parse_args().output
    require_full(root)
    import lpips
    lp = lpips.LPIPS(net='alex').cuda().eval().requires_grad_(False)
    for method in METHODS:
        if method == 'native':
            continue
        rows = []
        for job in jobs():
            if job['method'] != method:
                continue
            native = dict(job,method='native')
            a,b = checked(root,native),checked(root,job)
            if a is None or b is None:
                raise RuntimeError('Missing pair '+str(job))
            if a[0]['hardware_gpu_uuid']!=b[0]['hardware_gpu_uuid']:
                raise RuntimeError('GPU mismatch')
            target = folder(root,job)/'pair.json'
            key = dict(reference=a[1]['video_sha256'],prediction=b[1]['video_sha256'])
            if not target.exists():
                scores = score(load(folder(root,native)/'video.mp4'),load(folder(root,job)/'video.mp4'),lp)
                save(target, dict(hashes=key,per_frame=scores))
            data = read(target)
            if data['hashes'] != key or any(len(data['per_frame'][k]) != 121 for k in ('ssim','lpips','psnr')):
                raise ValueError('Stale or incomplete scores '+str(target))
            means = {k:float(np.mean(v)) for k,v in data['per_frame'].items()}
            if not all(math.isfinite(x) for x in means.values()):
                raise ValueError('Non-finite scores')
            rows.append(dict(id=job['id'],seed=job['seed'],**means))
            if len(rows)%50==0:
                print(method,len(rows),flush=True)
        save(root/(method+'_pairs.json'),dict(
            videos=len(rows),rows=rows,
            mean={k:float(np.mean([r[k] for r in rows])) for k in ('ssim','lpips','psnr')}))


if __name__=='__main__':
    main()
