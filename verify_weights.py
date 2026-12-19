"""Validate the release locally, without GPU inference or network access."""
from pathlib import Path
from runtime import ROOT, read, sha


def verify(path):
    pin = read(ROOT/'weights/manifest.json')
    info = pin['restorer']
    path = Path(path)
    if path.stat().st_size != info['bytes'] or sha(path)!=info['sha256']:
        raise RuntimeError('Expected the independent release asset, not a training or V5 checkpoint')
    src = read(ROOT/'configs/training_provenance.json')
    training = src['training']
    for name,digest in src['restore_source'].items():
        if sha(ROOT/name)!=digest:
            raise RuntimeError('Modified inference source '+name)
    if (sha(ROOT/'configs/calibration.json')!=pin['calibration_sha256']
            or training['calibration_sha256']!=pin['calibration_sha256']
            or training['quality_model_sha256']!=info['source_sha256']):
        raise RuntimeError('Training manifest mismatch')
    cal = read(ROOT/'configs/calibration.json')
    if (cal['restoration_checkpoint_sha256']!=training['restore_weights']
            or len(set(cal['validation_ids']))!=50 or cal['test_ids_used']):
        raise RuntimeError('Calibration mismatch')
    import torch
    from restore.models.bundle import RestorationBundle
    torch.set_num_threads(6)
    net, obj = RestorationBundle.load(path,device='cpu')
    if (len(obj['model'])!=info['tensors'] or obj['step']!=training['restore_step']
            or obj['quality_training_steps']!=training['quality_step']):
        raise ValueError('Unexpected checkpoint contents')
    with torch.inference_mode():
        torch.manual_seed(0)
        sample = torch.randn(1,128,3,22,38)
        output, confidence, _ = net(sample,0.6)
        if (sample.shape!=output.shape or confidence.shape!=(1,1,3,22,38)
                or not torch.isfinite(output).all() or not torch.isfinite(confidence).all()):
            raise RuntimeError('Restorer forward test failed')
    print('Verified',info['tensors'],'tensors, strict CPU load and forward pass',info['sha256'])


if __name__=='__main__':
    verify(ROOT/'weights'/read(ROOT/'weights/manifest.json')['restorer']['filename'])
