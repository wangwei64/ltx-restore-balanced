"""One inference request per pipeline. Preserve the upstream sampler and VAE."""
import torch
from ltx_video.pipelines.pipeline_ltx_video import LTXVideoPipeline
from restore.native import NativeAdapter, create_ltx_video_pipeline


class SingleRequest(LTXVideoPipeline):
    @property
    def _execution_device(self):
        return torch.device("cuda")

    def encode_prompt(self, *args, **kwargs):
        if self.text_encoder is None:
            raise RuntimeError("A balanced pipeline can only serve one request")
        result = super().encode_prompt(*args, **kwargs)
        self.text_encoder = None
        torch.cuda.empty_cache()
        return result

    def tone_map_latents(self, *args, **kwargs):
        # The pinned upstream pipeline calls this after the final denoising step.
        self.transformer.to_empty(device="meta")
        torch.cuda.empty_cache()
        self.vae.cuda()
        return super().tone_map_latents(*args, **kwargs)


class BalancedAdapter(NativeAdapter):
    def __init__(self, checkpoint, text_encoder):
        p = create_ltx_video_pipeline(str(checkpoint), "bfloat16", str(text_encoder),
                                      sampler="from_checkpoint", device="cpu", enhance_prompt=False)
        for model in (p.vae, p.transformer, p.text_encoder):
            model.eval().requires_grad_(False)
        p.__class__ = SingleRequest
        p.set_progress_bar_config(disable=True)
        p.text_encoder.cuda()
        p.transformer.cuda()
        torch.cuda.synchronize()
        self.pipe = p
