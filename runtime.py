"""One generation protocol and reversible method selection for external LTX."""
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

ROOT=Path(__file__).resolve().parent

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');tmp.replace(path)
def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def completed_run(out,key):
    out=Path(out)
    if not (out/'completed.json').exists():return None
    done=read(out/'completed.json')
    if done['request_sha256']!=key or done['video_sha256']!=sha(out/'video.mp4') or done['run_sha256']!=sha(out/'run.json'):raise RuntimeError('Existing output does not match request or checksums: '+str(out))
    return read(out/'run.json')

def restoration_config(preset):
    config=dict(read(ROOT/'configs/base_profile.json')['controller'])
    config.update(preset['controller_overrides']);config['budget']=preset['beta']
    calibration=read(ROOT/'configs/calibration.json')
    return config,calibration

def configuration(path=None):
    value=read(path or ROOT/'configs/generation.json')
    required=set(read(ROOT/'configs/generation.json'))
    if set(value)!=required:raise ValueError('Generation config must contain all and only the documented fields')
    if value['guidance_scale']<=1 or value['stg_scale']<=0:raise ValueError('These adapters require native negative/positive/STG batch=3')
    if value['height']%32 or value['width']%32 or (value['frames']-1)%8:raise ValueError('LTX shape must be 32n x 32n, 8n+1 frames')
    if value!=read(ROOT/'configs/generation.json'):raise ValueError('This release uses a fixed generation profile')
    return value

def paths(path=None):
    values=read(path) if path else dict(ltx_repo=ROOT.parent/'LTX-Video',checkpoint=ROOT/'models'/read(ROOT/'configs/external_models.json')['checkpoint']['filename'],text_encoder=ROOT/'models/text_encoder_reference')
    for key,env in [('ltx_repo','LTX_REPO'),('checkpoint','LTX_CHECKPOINT'),('text_encoder','LTX_TEXT_ENCODER')]:
        val=os.environ.get(env,values.get(key))
        if not val:raise ValueError('Set '+env+' or supply --paths configs/paths.local.json')
        values[key]=str(Path(val).expanduser().resolve())
        if not Path(values[key]).exists():raise FileNotFoundError(values[key])
    values['restorer']=str(Path(os.environ.get('LTX_RESTORER',values.get('restorer',ROOT/'weights/ltx-independent-restorer.pt'))).expanduser().resolve())
    return values

def doctor(values,verify_weights=False):
    provenance=read(ROOT/'configs/training_provenance.json')['environment']
    for name,expected in provenance['native_source_sha256'].items():
        if sha(Path(values['ltx_repo'])/name)!=expected:raise RuntimeError('External LTX source mismatch: '+name)
    for name,expected in read(ROOT/'configs/training_provenance.json')['restore_source'].items():
        if sha(ROOT/name)!=expected:raise RuntimeError('Core source mismatch: '+name)
    packages={name:importlib.metadata.version(name) for name in provenance['packages']}
    # Match the validated inference stack; version drift requires explicit new validation.
    for name,expected in provenance['packages'].items():
        if packages[name]!=expected:raise RuntimeError(f'Expected {name}=={expected}; found {packages[name]}')
    result={'external_source_verified':True,'packages':packages,'ltx_commit':provenance['declared_upstream_commit']}
    if verify_weights:
        pin=read(ROOT/'weights/manifest.json')
        if sha(ROOT/'configs/calibration.json')!=pin['calibration_sha256']:raise RuntimeError('Calibration mismatch')
        if sha(values['restorer'])!=pin['restorer']['sha256']:raise RuntimeError('Restorer checksum mismatch')
        result['restorer_sha256']=pin['restorer']['sha256']
    return result

def verify_external_models(values):
    manifest=read(ROOT/'configs/external_models.json')
    actual=sha(values['checkpoint'])
    if actual!=manifest['checkpoint']['sha256']:raise RuntimeError('Expected original LTX 2B 0.9.6 checkpoint; checksum differs')
    safe_index=Path(values['text_encoder'])/'text_encoder/model.safetensors.index.json'
    safe_single=Path(values['text_encoder'])/'text_encoder/model.safetensors'
    if safe_single.exists():raise RuntimeError('Unexpected single-file text encoder checkpoint')
    if (Path(values['text_encoder'])/'text_encoder/pytorch_model.bin').exists():raise RuntimeError('Unexpected single-file binary text encoder checkpoint')
    variant='text_encoder_safetensors' if safe_index.exists() else 'text_encoder'
    for name,meta in manifest[variant].items():
        p=Path(values['text_encoder'])/name
        if p.stat().st_size!=meta['bytes'] or sha(p)!=meta['sha256']:raise RuntimeError('Text encoder file differs: '+name)
    return {'checkpoint_sha256':actual,'text_encoder_manifest_sha256':fingerprint(manifest[variant]),'text_encoder_storage':variant}

class GPUContended(RuntimeError):pass

def selected_gpu_uuid(cuda_uuid):
    # PyTorch 2.5 exposes the UUID without NVML's GPU- prefix.
    try:candidate='GPU-'+str(uuid.UUID(str(cuda_uuid).removeprefix('GPU-')))
    except ValueError as error:raise RuntimeError('CUDA GPU UUID unavailable') from error
    available=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=10)
    matches=[line.strip() for line in available.splitlines() if line.strip().lower()==candidate.lower()]
    if len(matches)!=1:raise RuntimeError('Selected CUDA GPU does not match an NVML GPU UUID')
    return matches[0]

class TimingGuard:
    def __init__(self,gpu_uuid):
        self.uuid=gpu_uuid;self.seen=set();self.errors=[];self.stop=threading.Event()
    def sample(self):
        try:
            output=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=10)
            for line in output.splitlines():
                fields=[x.strip() for x in line.split(',')]
                if len(fields)==2 and fields[0]==self.uuid and int(fields[1])!=os.getpid():self.seen.add(int(fields[1]))
        except Exception as exc:self.errors.append(type(exc).__name__)
    def verify(self):
        if self.errors:raise RuntimeError('Cannot validate exclusive timing: '+','.join(self.errors))
        if self.seen:raise GPUContended('Other processes overlapped this GPU: '+str(sorted(self.seen)))
    def poll(self):
        while not self.stop.wait(1):self.sample()
    def __enter__(self):
        self.sample();self.verify();self.worker=threading.Thread(target=self.poll,daemon=True);self.worker.start();return self
    def __exit__(self,*args):self.stop.set();self.worker.join();self.sample()

class Runner:
    def __init__(self,path_config=None,generation_config=None):
        os.environ.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID')
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
        os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
        self.paths=paths(path_config);self.generation=configuration(generation_config)
        self.doctor=doctor(self.paths,verify_weights=True)
        sys.path.insert(0,self.paths['ltx_repo'])
        import torch
        from balanced import BalancedAdapter
        self.adapter_class=BalancedAdapter
        if torch.cuda.device_count()!=1:raise RuntimeError('Select exactly one GPU per process using CUDA_VISIBLE_DEVICES')
        if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 CUDA required')
        torch.set_num_threads(6)
        self.torch=torch;properties=torch.cuda.get_device_properties(0);self.gpu_uuid=selected_gpu_uuid(properties.uuid)
        self.hardware={'gpu_name':properties.name,'gpu_uuid':self.gpu_uuid,'compute_capability':[properties.major,properties.minor],'total_memory_bytes':properties.total_memory,'software':self.doctor['packages']}
        code_files=[*ROOT.joinpath('restore').rglob('*.py'),ROOT/'balanced.py',ROOT/'runtime.py']
        self.identity={'code_sha256':fingerprint({str(p.relative_to(ROOT)):sha(p) for p in code_files}),
                       **verify_external_models(self.paths),'external_source_sha256':fingerprint(read(ROOT/'configs/training_provenance.json')['environment']['native_source_sha256'])}

        self.methods = read(ROOT/'configs/methods.json')
        self.identity.update(placement='balanced', release=read(ROOT/'weights/manifest.json')['tag'])
        self.restorer = None

    def generate(self, prompt, seed, method, out, keep_latents=False):
        from restore.models.bundle import RestorationBundle
        from restore.pipeline import RestorationController
        preset = self.methods[method]
        identity = dict(self.identity)
        accelerated = preset['method'] == 'ours'
        if accelerated:
            cfg, cal = restoration_config(preset)
            identity.update(restorer_sha256=self.doctor['restorer_sha256'],
                            calibration_sha256=sha(ROOT/'configs/calibration.json'),
                            controller_config_sha256=fingerprint(cfg))
        request = dict(prompt=prompt, seed=seed, method=method, preset=preset,
                       generation=self.generation, identity=identity)
        key, out = fingerprint(request), Path(out).resolve()
        previous = completed_run(out, key)
        if previous is not None:
            return previous
        if out.exists():
            archive = out.parent/'partial_runs'/(out.name+'_'+str(time.time_ns()))
            archive.parent.mkdir(exist_ok=True)
            out.rename(archive)
        guard = TimingGuard(self.gpu_uuid)
        guard.sample()
        guard.verify()
        start = time.monotonic()
        # Never keep a consumed encoder or meta transformer across jobs.
        gc.collect()
        self.torch.cuda.empty_cache()
        adapter = self.adapter_class(self.paths['checkpoint'], self.paths['text_encoder'])
        controller = None
        if accelerated:
            if self.restorer is None:
                self.restorer = RestorationBundle.load(self.paths['restorer'], device='cpu')[0]
                if self.restorer.checkpoint_sha256 != identity['restorer_sha256']:
                    raise ValueError('Restorer changed after preflight')
            controller = RestorationController(self.restorer.cuda(), calibration=cal, **cfg)
        try:
            with guard:
                run = adapter.generate(prompt, seed, out, controller=controller,
                                       capture=(), decode=True, **self.generation)
            guard.verify()
            snapshot = self.torch.load(out/'latents.pt', map_location='cpu', weights_only=True)
            if not self.torch.isfinite(snapshot['snapshots']['final']).all().item():
                raise ValueError('Non-finite final latent')
            if accelerated and (run['warmup'] != 10 or run['budget'] != preset['beta']
                                or run['checkpoint_sha256'] != identity['restorer_sha256']
                                or run['mode'] != 'restore_fast' or run['tolerance'] != 0.01
                                or [event['step'] for event in run['refresh_events']] != list(range(11,51))):
                raise ValueError('Restore path or refresh schedule mismatch')
            import av
            with av.open(str(out/'video.mp4')) as video:
                stream = video.streams.video[0]
                if (stream.width, stream.height, stream.frames, float(stream.average_rate)) != (1216, 704, 121, 30):
                    raise ValueError('Bad video stream')
            run.update(method=method, method_preset=preset, request=request, request_sha256=key,
                       placement='balanced', weight_source='independent' if accelerated else 'native',
                       hardware_gpu_uuid=self.gpu_uuid, hardware=self.hardware, exclusive_gpu_timing_verified=True,
                       peak_reserved_gib=self.torch.cuda.max_memory_reserved()/2**30,
                       job_seconds=time.monotonic()-start)
            save(out/'run.json', run)
            if not keep_latents:
                (out/'latents.pt').unlink()
            save(out/'completed.json', dict(request_sha256=key, video_sha256=sha(out/'video.mp4'),
                                            run_sha256=sha(out/'run.json'), completed=time.time()))
            return run
        finally:
            if self.restorer is not None and accelerated:
                self.restorer.cpu()
            del controller, adapter
            gc.collect()
            self.torch.cuda.empty_cache()
