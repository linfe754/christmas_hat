import copy
import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from . import editor
from .catalog import STYLES
from .placement import Placement
from .validation import export_png, validate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def child(folder, relative):
    path=(folder/relative).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError('Project file paths must stay inside the project folder.')
    return path


def choices():
    base=editor.ROOT/'outputs/projects'
    items=[]
    for manifest in base.glob('*/project.json'):
        if manifest.parent.name.startswith('.tmp-'):
            continue
        try:
            data=json.loads(manifest.read_text(encoding='utf-8'))
            items.append((f"{data['name']} ({data['created_at'][:19].replace('T',' ')})",manifest.parent.name))
        except (ValueError, KeyError):
            continue
    return sorted(items,key=lambda row:row[1],reverse=True)


def save_project(session, name, base_dir=None):
    if digest(session.source_path)!=session.source_hash:
        raise ValueError('Project save blocked: source file has changed.')
    rendered,allowed,qa=editor.render(session)
    if qa['status']!='PASS':
        raise ValueError('Project save blocked: pixel validation failed.')
    base=Path(base_dir) if base_dir else editor.ROOT/'outputs/projects'
    base.mkdir(parents=True,exist_ok=True)
    identifier=datetime.now().strftime('%Y%m%d-%H%M%S-')+uuid4().hex[:8]
    stage=child(base,'.tmp-'+identifier)
    target=child(base,identifier)
    stage.mkdir();(stage/'assets').mkdir()
    source_name='source'+session.source_path.suffix.lower()
    (stage/source_name).write_bytes(session.source_path.read_bytes())
    Image.fromarray(session.original).save(stage/'original.png')
    Image.fromarray(session.protection.astype(np.uint8)*255).save(stage/'protection.png')
    mask_reference=None
    if session.mask_reference is not None:
        mask_reference='mask_reference.png'
        Image.fromarray(session.mask_reference.astype(np.uint8)*255).save(stage/mask_reference)
    prior=None
    if session.prior_protection_path:
        prior='prior_protection.png'
        (stage/prior).write_bytes((editor.ROOT/session.prior_protection_path).read_bytes())
    for filename in {value.filename for value in STYLES.values()}:
        source=(session.asset_root or editor.ROOT)/'assets'/filename
        (stage/'assets'/filename).write_bytes(source.read_bytes())
    attribution=editor.ROOT/'assets/ATTRIBUTION.md'
    if attribution.exists():
        (stage/'assets/ATTRIBUTION.md').write_bytes(attribution.read_bytes())
    for filename in ['additional_sources.json','photo_sources.json']:
        source=editor.ROOT/'assets'/filename
        if source.exists():
            (stage/'assets'/filename).write_bytes(source.read_bytes())
    report=export_png(stage/'edited.png',session.original,rendered,session.protection,allowed,
                       len(session.placements),qa['accessories_added'])
    (stage/'qa_report.json').write_text(json.dumps(dict(qa,**report),indent=2))
    rows=[dict(asdict(p),enabled=e,style=style,head_fit=session.head_fits[i] if session.head_fits else None)
          for i,(p,e,style) in enumerate(zip(session.placements,session.enabled,session.styles))]
    manifest={'format':'local-christmas-hats','version':1,'renderer_version':1,
              'name':str(name).strip()[:100] or 'Untitled project',
              'created_at':datetime.now().astimezone().isoformat(timespec='seconds'),
              'source':source_name,'source_sha256':session.source_hash,
              'dimensions':[session.original.shape[1],session.original.shape[0]],
              'protection_profile':session.protection_profile,'prior_protection':prior,
              'mask_reference':mask_reference,'mask_revisions':session.mask_revisions,
              'placements':rows,'layer_order':session.layer_order or list(range(len(rows))),
              'files':{str(p.relative_to(stage)).replace('\\','/'):digest(p) for p in stage.rglob('*') if p.is_file()}}
    (stage/'project.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    load_project(stage/'project.json')
    stage.rename(target)
    return target/'project.json'


def load_project(manifest_path):
    manifest_path=Path(manifest_path).resolve();folder=manifest_path.parent
    data=json.loads(manifest_path.read_text(encoding='utf-8'))
    if data.get('format')!='local-christmas-hats' or data.get('version')!=1 or data.get('renderer_version')!=1:
        raise ValueError('Unsupported project format or renderer version.')
    for relative,expected in data['files'].items():
        path=child(folder,relative)
        if not path.is_file() or digest(path)!=expected:
            raise ValueError(f'Project file is missing or changed: {relative}')
    source=child(folder,data['source'])
    if digest(source)!=data['source_sha256']:
        raise ValueError('Project source hash does not match.')
    with Image.open(child(folder,'original.png')) as image:
        original=np.array(image.convert('RGB'))
    with Image.open(source) as image:
        decoded=np.array(image.convert('RGB'))
    if not np.array_equal(original,decoded) or list(original.shape[1::-1])!=data['dimensions']:
        raise ValueError('Project reference pixels do not match its source.')
    with Image.open(child(folder,'protection.png')) as image:
        raw_mask=np.array(image)
    if raw_mask.shape!=original.shape[:2] or not np.isin(raw_mask,[0,255]).all():
        raise ValueError('Invalid project protection mask.')
    rows=data['placements']
    if not rows or any(r['style'] not in STYLES for r in rows):
        raise ValueError('Project has no faces or contains an unavailable style.')
    placements=[Placement(**{k:r[k] for k in ('center_x','bottom_y','width','angle')}) for r in rows]
    if any(p.width<1 or not all(np.isfinite(v) for v in asdict(p).values()) for p in placements):
        raise ValueError('Project contains invalid hat controls.')
    original.flags.writeable=False
    protection=raw_mask>0;protection.flags.writeable=False
    session=editor.EditorSession(original,protection,placements,list(placements),
                                  [bool(r['enabled']) for r in rows],source,data['source_sha256'])
    session.styles=[r['style'] for r in rows];session.default_styles=list(session.styles)
    session.default_enabled=list(session.enabled)
    session.head_fits=[r.get('head_fit') for r in rows];session.default_head_fits=copy.deepcopy(session.head_fits)
    session.layer_order=data['layer_order'];session.protection_profile=data['protection_profile']
    session.mask_saved=protection.copy()
    session.mask_revisions=int(data.get('mask_revisions',0))
    if data.get('mask_reference'):
        with Image.open(child(folder,data['mask_reference'])) as image:
            reference=np.array(image)
        if reference.shape!=protection.shape or not np.isin(reference,[0,255]).all():
            raise ValueError('Invalid mask review reference.')
        session.mask_reference=reference>0
        session.mask_reference.flags.writeable=False
    session.asset_root=folder
    session.prior_protection_path=str(child(folder,data['prior_protection'])) if data.get('prior_protection') else None
    rendered,allowed,qa=editor.render(session)
    with Image.open(child(folder,'edited.png')) as image:
        approved=np.array(image)
    if qa['status']!='PASS' or not np.array_equal(rendered,approved):
        raise ValueError('Reopened project does not reproduce its saved PNG exactly.')
    if validate(original,approved,protection,allowed,len(rows),qa['accessories_added'])['status']!='PASS':
        raise ValueError('Saved project PNG fails preservation checks.')
    return session

def remember_project(manifest_path):
    base=editor.ROOT/'outputs/projects'
    manifest_path=Path(manifest_path).resolve()
    if manifest_path.name!='project.json' or manifest_path.parent.parent!=base.resolve():
        raise ValueError('Only projects in the local project collection can be remembered.')
    (base/'recent.json').write_text(json.dumps({'project_id':manifest_path.parent.name}))


def recent_manifest():
    base=editor.ROOT/'outputs/projects';pointer=base/'recent.json'
    if not pointer.exists():
        return None
    identifier=json.loads(pointer.read_text())['project_id']
    path=child(base,identifier)/'project.json'
    if not path.is_file():
        raise ValueError('The last project is missing. Restore its folder or select another saved project.')
    return path
