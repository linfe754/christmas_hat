import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from .catalog import STYLES, load_asset
from .compositing import composite
from .head_fitting import contour_layer
from .finishing import finish_accessory
from .placement import Placement, accessory_layer, authorize_layer, fit_placement
from .validation import export_png, validate

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class EditorSession:
    original: np.ndarray
    protection: np.ndarray
    placements: list[Placement]
    defaults: list[Placement]
    enabled: list[bool]
    source_path: Path
    source_hash: str
    mask_saved: np.ndarray | None = None
    mask_reference: np.ndarray | None = None
    mask_undo: list = field(default_factory=list)
    mask_redo: list = field(default_factory=list)
    mask_revisions: int = 0
    asset_root: Path | None = None
    default_enabled: list[bool] = field(default_factory=list)
    prior_protection_path: str | None = None
    layer_order: list[int] = field(default_factory=list)
    head_fits: list = field(default_factory=list)
    default_head_fits: list = field(default_factory=list)
    protection_profile: str = 'conservative_v1'
    default_styles: list[str] = field(default_factory=list)
    styles: list[str] = field(default_factory=list)
    token: str = field(default_factory=lambda: uuid4().hex)


def load_team_photo() -> EditorSession:
    output = ROOT / 'outputs'
    detections = json.loads((output / 'detections.json').read_text())
    metadata = json.loads((output / 'protection_report.json').read_text())
    source = ROOT / 'raw' / detections['source']
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != detections['source_sha256'] or digest != metadata['source_sha256']:
        raise ValueError('The source photograph has changed. Rerun detection and mask review.')
    with Image.open(source) as image:
        original = np.array(image.convert('RGB'))
    original.flags.writeable = False
    profile_path = output / 'active_project.json'
    profile = json.loads(profile_path.read_text()) if profile_path.exists() else {}
    if profile and profile['source_sha256'] != digest:
        raise ValueError('Refined profile does not match this source image.')
    mask_path = ROOT / profile.get('protection_mask', 'outputs/protection_mask.png')
    with Image.open(mask_path) as image:
        protection = np.array(image) > 0
    if protection.shape != original.shape[:2]:
        raise ValueError('Protection mask does not match the photograph.')
    protection.flags.writeable = False
    placement_path = ROOT / profile.get('placements', 'outputs/placements.json')
    saved = json.loads(placement_path.read_text())
    placements = [Placement(**{k:row[k] for k in ('center_x','bottom_y','width','angle')}) for row in saved]
    if len(placements) != len(detections['faces']):
        raise ValueError('Placement count does not match the face detections.')
    session = EditorSession(original, protection, placements, copy.copy(placements),
                            [True]*len(placements), source, digest)
    if profile:
        session.styles = [row['style'] for row in saved]
        if any(style not in STYLES for style in session.styles):
            raise ValueError('The saved profile contains an unavailable style.')
        session.default_styles = list(session.styles)
        session.head_fits = [row.get('head_fit') for row in saved]
        session.default_head_fits = copy.deepcopy(session.head_fits)
        session.enabled = [row.get('enabled', True) for row in saved]
        session.protection_profile = profile['id']
        session.layer_order = profile.get('layer_order', list(range(len(placements))))
        session.prior_protection_path = profile.get('prior_protection')
        return session
    return reset_hats(session)


def update_hat(session: EditorSession, index: int, x: float, y: float,
               width: float, angle: float, enabled: bool, style_id: str | None = None) -> EditorSession:
    if not 0 <= index < len(session.placements):
        raise ValueError('Select a valid person.')
    if not all(np.isfinite(v) for v in (x, y, width, angle)) or width < 1:
        raise ValueError('Hat controls must contain finite values and a positive width.')
    if style_id is not None and style_id not in STYLES:
        raise ValueError('Unknown hat style.')
    if not session.styles:
        session.styles = ['classic']*len(session.placements)
    if style_id is not None:
        session.styles[index] = style_id
        if session.head_fits and session.head_fits[index]:
            session.head_fits[index] = copy.deepcopy(session.head_fits[index])
            session.head_fits[index]['style'] = style_id
    session.placements[index] = Placement(float(x), float(y), round(width), float(angle))
    session.enabled[index] = bool(enabled)
    return session


def render(session: EditorSession):
    session.original.flags.writeable = False
    session.protection.flags.writeable = False
    layers = []
    if not session.styles:
        session.styles = ['classic']*len(session.placements)
    allowed = np.zeros(session.protection.shape, dtype=bool)
    clipped = 0
    accessory_count = 0
    order = session.layer_order or list(range(len(session.placements)))
    if sorted(order) != list(range(len(session.placements))):
        raise ValueError('Layer order must contain each person exactly once.')
    for index in order:
        placement, enabled, style_id = session.placements[index], session.enabled[index], session.styles[index]
        if not enabled:
            continue
        style = STYLES[style_id]
        asset = load_asset(session.asset_root or ROOT, style_id)
        fit = session.head_fits[index] if session.head_fits else None
        if fit and fit['style'] == style_id:
            layer = contour_layer(asset, placement, fit, session.original.shape[:2])
        else:
            layer = accessory_layer(asset, placement, session.original.shape[:2], style.brim_anchor)
        if fit and fit.get('finish', False):
            layer, shadow = finish_accessory(layer, session.original, session.protection, placement, fit)
            safe_shadow, shadow_region = authorize_layer(shadow, session.protection)
            if np.any(shadow_region):
                layers.append(safe_shadow)
                allowed |= shadow_region
        clipped += int(np.count_nonzero((layer[:, :, 3] > 0) & session.protection))
        safe, region = authorize_layer(layer, session.protection)
        if np.any(region):
            layers.append(safe)
            accessory_count += 1
            allowed |= region
    edited = composite(session.original, layers, allowed, session.protection)
    for fit in session.head_fits:
        if fit and fit.get('restore_original_pixels'):
            coordinates = np.asarray(fit['restore_original_pixels'], dtype=int)
            if coordinates.ndim != 2 or coordinates.shape[1] != 2:
                raise ValueError('Original-pixel corrections must be x/y pairs.')
            x, y = coordinates.T
            if np.any(x<0) or np.any(y<0) or np.any(x>=edited.shape[1]) or np.any(y>=edited.shape[0]):
                raise ValueError('Original-pixel correction is outside the photograph.')
            edited[y, x] = session.original[y, x]
    qa = validate(session.original, edited, session.protection, allowed,
                  len(session.placements), accessory_count)
    qa['clipped_accessory_pixels'] = clipped
    if session.mask_reference is not None:
        qa['mask_pixels_added'] = int(np.count_nonzero(session.protection & ~session.mask_reference))
        qa['mask_pixels_removed'] = int(np.count_nonzero(session.mask_reference & ~session.protection))
        qa['mask_revisions'] = session.mask_revisions
    if session.prior_protection_path:
        with Image.open(ROOT / session.prior_protection_path) as image:
            prior = np.array(image) > 0
        qa['authorised_upper_pixels_covered'] = int(np.count_nonzero(
            np.any(edited != session.original, axis=2) & prior & ~session.protection))
    return edited, allowed, qa


def save(session: EditorSession):
    if hashlib.sha256(session.source_path.read_bytes()).hexdigest() != session.source_hash:
        raise ValueError('Export blocked: the source file has changed since loading.')
    edited, allowed, qa = render(session)
    directory = ROOT / 'outputs' / session.token
    report = export_png(directory / 'edited.png', session.original, edited,
                        session.protection, allowed, len(session.placements), qa['accessories_added'])
    report['clipped_accessory_pixels'] = qa['clipped_accessory_pixels']
    for key in ['mask_pixels_added','mask_pixels_removed','mask_revisions']:
        if key in qa:report[key] = qa[key]
    if 'authorised_upper_pixels_covered' in qa:
        report['authorised_upper_pixels_covered'] = qa['authorised_upper_pixels_covered']
    report['source_sha256'] = session.source_hash
    report['protection_profile'] = session.protection_profile
    report['layer_order_back_to_front'] = [i+1 for i in (session.layer_order or list(range(len(session.placements))))]
    Image.fromarray(session.protection.astype(np.uint8)*255).save(directory / 'protection_mask.png')
    if session.mask_reference is not None:
        Image.fromarray(session.mask_reference.astype(np.uint8)*255).save(directory / 'mask_review_reference.png')
    Image.fromarray(allowed.astype(np.uint8)*255).save(directory / 'authorized_regions.png')
    (directory / 'qa_report.json').write_text(json.dumps(report, indent=2))
    (directory / 'placements.json').write_text(json.dumps([
        dict(asdict(p), enabled=e, style=s, head_fit=session.head_fits[i] if session.head_fits else None)
        for i, (p, e, s) in enumerate(zip(session.placements, session.enabled, session.styles))
    ], indent=2))
    return directory / 'edited.png', report


def mix_styles(session: EditorSession, seed=None):
    import random
    from dataclasses import replace

    rng = random.Random(seed)
    count = len(session.placements)
    order = sorted(range(count), key=lambda i: session.defaults[i].width, reverse=True)
    compact = ['classic', 'holly', 'velvet']
    rng.shuffle(compact)
    session.styles = ['classic']*count
    for i, style_id in zip(order[:2], compact[:2]):
        session.styles[i] = style_id
    remainder = [key for key in STYLES if key not in compact[:2]]
    rng.shuffle(remainder)
    for number, i in enumerate(order[2:]):
        session.styles[i] = remainder[number % len(remainder)]
    fitted = []
    mixed_fits = []
    for i, (base, style_id) in enumerate(zip(session.defaults, session.styles)):
        if session.default_head_fits and session.default_head_fits[i]:
            fit = copy.deepcopy(session.default_head_fits[i])
            fit['style'] = style_id
            mixed_fits.append(fit)
            fitted.append(base)
            continue
        mixed_fits.append(None)
        style = STYLES[style_id]
        candidate = replace(base, width=round(base.width*style.width_factor))
        candidate, _ = fit_placement(load_asset(session.asset_root or ROOT, style_id), candidate,
                                     session.protection, style.brim_anchor)
        fitted.append(candidate)
    session.placements = fitted
    session.head_fits = mixed_fits
    return session


def reset_hats(session: EditorSession):
    session.enabled = list(session.default_enabled) if session.default_enabled else [True]*len(session.defaults)
    if session.default_styles:
        session.head_fits = copy.deepcopy(session.default_head_fits)
        session.placements = list(session.defaults)
        session.styles = list(session.default_styles)
        return session
    return mix_styles(session, seed=42)
