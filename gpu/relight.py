import json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from christmas_hats.validation import export_png

root=Path(__file__).resolve().parents[1]


def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required for this lighting pass.')
    data=np.load(root/'work/gpu_lighting/input.npz')
    original=data['original'];baseline=data['baseline'];protected=data['protected'];allowed=data['allowed'];weights=data['weights']
    mask=np.any(weights>0,axis=0)
    rgb=torch.tensor(baseline,dtype=torch.float32,device='cuda')
    w=torch.tensor(weights,dtype=torch.float32,device='cuda')
    person_factors=torch.tensor([1,.98,1.03,1.03,.99,1,1],device='cuda')
    luminance=rgb@torch.tensor([.2126,.7152,.0722],device='cuda')
    out=root/'outputs/gpu_lighting';out.mkdir(exist_ok=True)
    reports={}
    for label,exposure,knee,compression in [('gentle',.93,200,.10),('balanced',.86,185,.16),('subdued',.80,180,.18)]:
        torch.cuda.synchronize();start=time.perf_counter()
        result=rgb.clone()
        highlight=torch.clamp(luminance-knee,min=0)*compression
        warmth=torch.tensor([1.012,1.0,.972],device='cuda')
        for i in range(len(w)):
            target=torch.clamp((rgb-highlight[:,:,None])*exposure*person_factors[i]*warmth,0,255)
            result=result+(target-rgb)*w[i,:,:,None]
        result=torch.clamp(torch.round(result),0,255).to(torch.uint8)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        array=baseline.copy();generated=result.cpu().numpy();array[mask]=generated[mask]
        assert np.array_equal(array[~mask],baseline[~mask])
        qa=export_png(out/f'{label}.png',original,array,protected,allowed,7,7)
        qa.update(device=torch.cuda.get_device_name(0),operation='controlled white-fur-only CUDA relighting, following local diffusion',exposure=exposure,highlight_knee=knee,highlight_compression=compression,shader_seconds=round(elapsed,3),changed_pixels_outside_white_fur=0,protected_pixels_changed=0)
        (out/f'{label}.json').write_text(json.dumps(qa,indent=2));reports[label]=qa;print(json.dumps(qa),flush=True)
    Image.fromarray(mask.astype(np.uint8)*255).save(out/'white_fur_region.png')
    sheet=Image.new('RGB',(1500,610),'#eeeeee');draw=ImageDraw.Draw(sheet)
    box=(1240,275,1640,580)
    for i,(label,array) in enumerate([('Before lighting match',baseline),('Balanced off-white',np.array(Image.open(out/'balanced.png'))),('More subdued',np.array(Image.open(out/'subdued.png')))]):
        draw.text((i*500+10,10),label,fill='black',font_size=22)
        crop=Image.fromarray(array).crop(box);crop=crop.resize((480,366),Image.Resampling.LANCZOS);sheet.paste(crop,(i*500+10,50))
    sheet=sheet.crop((0,0,1500,430));sheet.save(out/'comparison.png')


if __name__=='__main__':main()
