from pathlib import Path
import numpy as np
from PIL import Image
from christmas_hats.projects import load_project,recent_manifest
from christmas_hats.editor import ROOT,render
from christmas_hats.catalog import load_asset,STYLES
from christmas_hats.head_fitting import contour_layer
from christmas_hats.placement import accessory_layer
from christmas_hats.finishing import finish_accessory
import json


def main():
    session=load_project(recent_manifest());_,allowed,_=render(session)
    weights=np.zeros((len(session.placements),*session.protection.shape),dtype=np.float16)
    blocked=np.zeros(session.protection.shape,dtype=bool)
    for index in reversed(session.layer_order):
        fit=session.head_fits[index];style=session.styles[index];asset=load_asset(session.asset_root or ROOT,style)
        layer=contour_layer(asset,session.placements[index],fit,session.protection.shape) if fit else accessory_layer(asset,session.placements[index],session.protection.shape,STYLES[style].brim_anchor)
        if fit and fit.get('finish'):layer,_=finish_accessory(layer,session.original,session.protection,session.placements[index],fit)
        rgb=layer[:,:,:3].astype(np.float32);high=rgb.max(axis=2);low=rgb.min(axis=2)
        saturation=(high-low)/np.maximum(high,1)
        neutral=np.clip((.48-saturation)/.25,0,1)
        brightness=np.clip((rgb.mean(axis=2)-95)/75,0,1)
        alpha=layer[:,:,3].astype(np.float32)/255
        weight=neutral*brightness*alpha;weight[session.protection|blocked]=0
        weights[index]=weight.astype(np.float16);blocked|=alpha>0
    baseline=np.array(Image.open(ROOT/'outputs/gpu_candidates/gpu_strength_0.45.png'))
    folder=ROOT/'work/gpu_lighting';folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/'input.npz',original=session.original,baseline=baseline,protected=session.protection,allowed=allowed,weights=weights)
    (folder/'input.json').write_text(json.dumps({'source_project':str(recent_manifest()),'source_sha256':session.source_hash,'input':'GPU moderate diffusion candidate','effect':'white-fur-only brightness/highlight matching'},indent=2))
    print('Prepared visible white-fur masks; protected pixels excluded.')


if __name__=='__main__':main()
