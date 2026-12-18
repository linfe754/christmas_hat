import argparse,json,os,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.environ['HF_HOME']=str(root/'models/.hf-cache')
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1';os.environ['DO_NOT_TRACK']='1'
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
import torch
from diffusers import StableDiffusionInpaintPipeline,DPMSolverMultistepScheduler
from christmas_hats.validation import export_png
from .compositing import merge_hat_crop

PROMPT='candid photograph, realistic red velvet Santa hat, soft off-white faux fur cuff and pompom, natural fabric folds, worn Christmas hat in an indoor restaurant, soft daylight from windows behind and to the left, warm subdued ambient light, natural soft shadows, matched exposure, detailed fabric texture, photorealistic'
NEGATIVE='cartoon, illustration, painting, drawing, CGI, plastic, glossy, oversaturated, studio lighting, harsh flash, text, letters, logo, extra pompom, distorted hat, face on hat'
REVISION='8a4288a76071f7280aedbdb3253bdb9e9d5d84bb'


def load_pipeline():
    if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable; refusing CPU fallback.')
    torch.backends.cudnn.benchmark=False
    print('GPU:',torch.cuda.get_device_name(0),flush=True)
    print('PyTorch:',torch.__version__,'CUDA runtime:',torch.version.cuda,flush=True)
    pipe=StableDiffusionInpaintPipeline.from_pretrained(root/'models/sd15_inpainting',torch_dtype=torch.float16,variant='fp16',use_safetensors=True,local_files_only=True,safety_checker=None,feature_extractor=None,requires_safety_checker=False)
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,use_karras_sigmas=True)
    pipe=pipe.to('cuda');pipe.enable_vae_slicing()
    return pipe


def refine_trial(pipe,folder,strength,seed):
    metadata=json.loads((folder/'input.json').read_text())
    with np.load(folder/'input.npz') as arrays:
        baseline=arrays['baseline'];original=arrays['original'];protected=arrays['protection'];allowed=arrays['allowed'];editable=arrays['editable']
    image=Image.open(folder/'crop.png').convert('RGB');mask=Image.open(folder/'crop_mask.png').convert('L')
    x,y,w,h=metadata['crop'];gate=editable[y:y+h,x:x+w]
    feather=np.clip(distance_transform_edt(gate)/5,0,1).astype(np.float32)*.85
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    with torch.inference_mode():
        generated=pipe(prompt=PROMPT,negative_prompt=NEGATIVE,image=image,mask_image=mask,width=512,height=512,strength=strength,num_inference_steps=36,guidance_scale=5.0,generator=torch.Generator(device='cuda').manual_seed(seed)).images[0]
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    candidate=np.array(generated.resize((w,h),Image.Resampling.LANCZOS))
    final=merge_hat_crop(baseline,candidate,editable,metadata['crop'],feather)
    assert np.array_equal(final[~editable],baseline[~editable])
    stats={'person':metadata['person'],'device':torch.cuda.get_device_name(0),'torch_version':torch.__version__,'cuda_runtime':torch.version.cuda,'strength':strength,'seed':seed,'inference_seconds':round(elapsed,2),'peak_vram_gib':round(torch.cuda.max_memory_allocated()/1024**3,2),'generated_changes_outside_selected_hat':0,'model_revision':REVISION}
    return final,editable,stats,metadata,(original,baseline,protected,allowed)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--strengths',default='0.25,0.38');parser.add_argument('--batch',action='store_true');args=parser.parse_args()
    strengths=list(map(float,args.strengths.split(',')))
    if any(not 0<value<=1 for value in strengths):raise ValueError('Strength must be between zero and one.')
    folders=sorted((root/'work/gpu_batch').glob('person_*')) if args.batch else [root/'work/gpu_trial']
    if not folders:raise ValueError('Prepare a safe refinement mask first.')
    pipe=load_pipeline();comparisons=[]
    output=root/'outputs/gpu_candidates' if args.batch else root/'outputs/gpu_trials'/f"person_{json.loads((folders[0]/'input.json').read_text())['person']}"
    output.mkdir(parents=True,exist_ok=True)
    for variant,strength in enumerate(strengths):
        combined=None;union=None;reports=[]
        for folder in folders:
            person=json.loads((folder/'input.json').read_text())['person'];seed=20261216+person*10+variant
            final,editable,stats,metadata,context=refine_trial(pipe,folder,strength,seed)
            original,baseline,protected,allowed=context
            if combined is None:combined=baseline.copy();union=np.zeros(editable.shape,dtype=bool)
            combined[editable]=final[editable];union|=editable;reports.append(stats)
            print(json.dumps(stats),flush=True)
        name=f'gpu_strength_{strength:.2f}'
        qa=export_png(output/f'{name}.png',original,combined,protected,allowed,metadata.get('face_count',7),metadata.get('accessory_count',7))
        assert np.array_equal(combined[~union],baseline[~union])
        Image.fromarray(union.astype(np.uint8)*255).save(output/f'{name}_generated_region.png')
        qa.update({'mode':'local GPU accessory-only inpainting','approved_project':metadata['approved_project'],'source_sha256':metadata['source_sha256'],'changed_pixels_outside_gpu_regions':0,'peak_vram_gib':max(r['peak_vram_gib'] for r in reports),'total_inference_seconds':round(sum(r['inference_seconds'] for r in reports),2),'trials':reports})
        (output/f'{name}.json').write_text(json.dumps(qa,indent=2));comparisons.append((f'GPU {strength:.2f}',combined))
    items=[('Approved composite',baseline),*comparisons]
    if args.batch:
        width=830;height=round(baseline.shape[0]*width/baseline.shape[1]);sheet=Image.new('RGB',(width*len(items),height+38),'#eeeeee')
        draw=ImageDraw.Draw(sheet)
        for i,(label,array) in enumerate(items):draw.text((i*width+12,8),label,fill='black',font_size=20);sheet.paste(Image.fromarray(array).resize((width,height),Image.Resampling.LANCZOS),(i*width,38))
    else:
        x,y,w,h=metadata['crop'];sheet=Image.new('RGB',(512*len(items),550),'#eeeeee');draw=ImageDraw.Draw(sheet)
        for i,(label,array) in enumerate(items):draw.text((i*512+12,8),label,fill='black',font_size=20);sheet.paste(Image.fromarray(array[y:y+h,x:x+w]).resize((512,512),Image.Resampling.LANCZOS),(i*512,38))
    sheet.save(output/'comparison.png');print('Comparison:',output/'comparison.png',flush=True)


if __name__=='__main__':main()
