import os
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.environ['HF_HOME']=str(root/'models/.hf-cache')
os.environ['HF_XET_CACHE']=str(root/'models/.hf-cache/xet')
os.environ['HF_HUB_DISABLE_XET']='1'
from huggingface_hub import snapshot_download
import json
repo='stable-diffusion-v1-5/stable-diffusion-inpainting'
revision='8a4288a76071f7280aedbdb3253bdb9e9d5d84bb'
patterns=['model_index.json','README.md','scheduler/scheduler_config.json','text_encoder/config.json','text_encoder/model.fp16.safetensors','tokenizer/*','unet/config.json','unet/diffusion_pytorch_model.fp16.safetensors','vae/config.json','vae/diffusion_pytorch_model.fp16.safetensors']
path=snapshot_download(repo_id=repo,revision=revision,allow_patterns=patterns,local_dir=root/'models/sd15_inpainting',max_workers=3)
(root/'models/sd15_inpainting/provenance.json').write_text(json.dumps({'repository':repo,'revision':revision,'source':'https://huggingface.co/'+repo,'purpose':'fully local accessory-only inpainting','weights':'fp16 safetensors'},indent=2))
print('Local model downloaded:',path)
