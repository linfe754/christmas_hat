import argparse,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from christmas_hats.projects import load_project,recent_manifest
from christmas_hats.editor import render,ROOT
from christmas_hats.catalog import load_asset,STYLES
from christmas_hats.head_fitting import contour_layer
from christmas_hats.placement import accessory_layer,authorize_layer
from christmas_hats.finishing import finish_accessory


def prepare_trial(person=7, folder=None):
    manifest=recent_manifest();session=load_project(manifest)
    baseline,allowed,qa=render(session)
    order=session.layer_order or list(range(len(session.placements)))
    layers={}
    for i in order:
        if not session.enabled[i]:continue
        style=session.styles[i];asset=load_asset(session.asset_root or ROOT,style);fit=session.head_fits[i]
        layer=contour_layer(asset,session.placements[i],fit,session.protection.shape) if fit else accessory_layer(asset,session.placements[i],session.protection.shape,STYLES[style].brim_anchor)
        if fit and fit.get('finish'):layer,_=finish_accessory(layer,session.original,session.protection,session.placements[i],fit)
        layers[i]=authorize_layer(layer,session.protection)[0]
    index=person-1
    if index not in layers:raise ValueError('Selected hat is disabled or missing.')
    blocked=np.zeros(session.protection.shape,dtype=bool)
    for i in reversed(order):
        if i not in layers:continue
        if i==index:break
        blocked|=layers[i][:,:,3]>0
    editable=(layers[index][:,:,3]>220)&~blocked&~session.protection
    editable=cv2.erode(editable.astype(np.uint8),np.ones((7,7),dtype=np.uint8)).astype(bool)
    ys,xs=np.where(editable)
    if not len(xs):raise ValueError('No safe interior hat pixels found.')
    height,width=editable.shape
    side=min(width,height,max(256,round(max(xs.ptp() if hasattr(xs,'ptp') else np.ptp(xs),np.ptp(ys))*1.6)))
    x=max(0,min(width-side,round((xs.min()+xs.max()-side)/2)))
    y=max(0,min(height-side,round((ys.min()+ys.max()-side)/2)))
    folder=Path(folder) if folder else ROOT/'work/gpu_trial';folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'input.npz',original=session.original,baseline=baseline,protection=session.protection,allowed=allowed,editable=editable)
    Image.fromarray(baseline).save(folder/'baseline.png');Image.fromarray(editable.astype(np.uint8)*255).save(folder/'editable.png')
    Image.fromarray(baseline[y:y+side,x:x+side]).resize((512,512),Image.Resampling.LANCZOS).save(folder/'crop.png')
    Image.fromarray(editable[y:y+side,x:x+side].astype(np.uint8)*255).resize((512,512),Image.Resampling.NEAREST).save(folder/'crop_mask.png')
    data={'person':person,'crop':[x,y,side,side],'approved_project':str(manifest),'source_sha256':session.source_hash,'safe_hat_pixels':int(editable.sum()),'baseline_qa':qa,'face_count':len(session.placements),'accessory_count':qa['accessories_added']}
    (folder/'input.json').write_text(json.dumps(data,indent=2));print(f'Prepared person {person}: {int(editable.sum())} safe hat pixels',flush=True)
    return folder


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--person',type=int,default=7);parser.add_argument('--all',action='store_true');args=parser.parse_args()
    if args.all:
        for person in range(1,8):prepare_trial(person,ROOT/'work/gpu_batch'/f'person_{person}')
    else:prepare_trial(args.person)
