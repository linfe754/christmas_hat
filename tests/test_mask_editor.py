import hashlib
import numpy as np
import pytest
from PIL import Image

from christmas_hats import editor,mask_editor,projects
from christmas_hats.placement import Placement


@pytest.fixture
def session(tmp_path,monkeypatch):
    monkeypatch.setattr(editor,'ROOT',tmp_path)
    (tmp_path/'assets').mkdir()
    for style in editor.STYLES.values():Image.new('RGBA',(20,20),(200,20,20,255)).save(tmp_path/'assets'/style.filename)
    rgb=np.full((80,100,3),110,dtype=np.uint8)
    source=tmp_path/'source.png';Image.fromarray(rgb).save(source)
    mask=np.zeros((80,100),dtype=bool);mask[30:60,30:60]=True
    p=Placement(50,40,40)
    s=editor.EditorSession(rgb,mask,[p],[p],[True],source,hashlib.sha256(source.read_bytes()).hexdigest())
    s.styles=['classic']
    return s


def drawing(session,color,where):
    layer=np.zeros((40,40,4),dtype=np.uint8);layer[where]=color
    mapping={'crop':[20,20,20,20],'display_size':[40,40],'session_token':session.token}
    return {'layers':[layer]},mapping


def test_zoomed_strokes_only_change_mapped_pixels_and_keep_original(session):
    before=session.original.copy()
    value,mapping=drawing(session,[34,197,94,255],(slice(4,8),slice(4,8)))
    assert mask_editor.apply_strokes(session,value,mapping)
    assert session.protection[22:24,22:24].all()
    assert not session.protection[20:22,20:22].any()
    assert np.array_equal(session.original,before)
    assert not session.protection.flags.writeable
    edited,allowed,qa=editor.render(session)
    assert qa['status']=='PASS'
    assert np.array_equal(edited[session.protection],session.original[session.protection])


def test_unprotect_undo_redo_and_reset(session):
    original_mask=session.protection.copy()
    value,mapping=drawing(session,[239,68,68,255],(slice(24,32),slice(24,32)))
    mask_editor.apply_strokes(session,value,mapping)
    removed=session.protection.copy()
    assert not removed[32:36,32:36].any()
    assert mask_editor.undo(session) and np.array_equal(session.protection,original_mask)
    assert mask_editor.redo(session) and np.array_equal(session.protection,removed)
    assert mask_editor.reset(session) and np.array_equal(session.protection,original_mask)
    assert mask_editor.undo(session) and np.array_equal(session.protection,removed)
    assert not session.mask_redo==[]


def test_old_project_view_is_rejected(session):
    value,mapping=drawing(session,[239,68,68,255],(slice(24,32),slice(24,32)))
    mapping['session_token']='old-session'
    with pytest.raises(ValueError,match='view changed'):
        mask_editor.apply_strokes(session,value,mapping)


def test_composite_background_is_not_interpreted_as_brush_strokes(session):
    before=session.protection.copy()
    assert not mask_editor.apply_strokes(session,{'layers':[],'composite':np.ones((40,40,4),dtype=np.uint8)*255},None)
    assert np.array_equal(before,session.protection)


def test_project_retains_current_mask_and_review_reference(session):
    original_mask=session.protection.copy()
    value,mapping=drawing(session,[239,68,68,255],(slice(24,32),slice(24,32)))
    mask_editor.apply_strokes(session,value,mapping)
    edited_mask=session.protection.copy()
    manifest=projects.save_project(session,'Edited protection')
    reopened=projects.load_project(manifest)
    assert np.array_equal(reopened.protection,edited_mask)
    assert np.array_equal(reopened.mask_reference,original_mask)
    assert reopened.mask_revisions==1
    mask_editor.ensure_history(reopened)
    assert np.array_equal(reopened.mask_saved,edited_mask)
    assert np.array_equal(mask_editor.review_image(reopened)[~original_mask],reopened.original[~original_mask])


def test_recovery_snapshot_matches_current_mask(session):
    mask_editor.ensure_history(session)
    mask_editor.save_recovery(session)
    directory=editor.ROOT/'outputs'/'mask_recovery'/session.token
    assert np.array_equal(np.array(Image.open(directory/'protection.png'))>0, session.protection)
    assert (directory/'review.json').exists()


def test_canvas_ignores_broken_display_png(tmp_path):
    from christmas_hats.mask_canvas import MaskCanvas
    from gradio.components.image_editor import EditorData
    from gradio.data_classes import FileData
    broken=tmp_path/'broken.png';broken.write_bytes(b'broken PNG')
    stroke=tmp_path/'stroke.png';Image.new('RGBA',(10,10),(239,68,68,255)).save(stroke)
    payload=EditorData(background=FileData(path=str(broken)),composite=FileData(path=str(broken)),
                       layers=[FileData(path=str(stroke))])
    result=MaskCanvas(type='numpy',image_mode='RGBA').preprocess(payload)
    assert len(result['layers'])==1
    assert result['layers'][0].shape==(10,10,4)


def test_mask_canvas_uses_builtin_browser_component():
    from christmas_hats.mask_canvas import MaskCanvas
    assert MaskCanvas().get_block_name() == 'imageeditor'


def test_manual_original_pixel_correction_survives_checkpoint(session,tmp_path):
    before,_,_=editor.render(session)
    assert not np.array_equal(before[20,50],session.original[20,50])
    session.head_fits=[{'style':'inactive-fit','restore_original_pixels':[[50,20]]}]
    corrected,_,qa=editor.render(session)
    assert np.array_equal(corrected[20,50],session.original[20,50])
    manifest=projects.save_project(session,'Restored edge',base_dir=tmp_path/'projects')
    reopened=projects.load_project(manifest)
    assert np.array_equal(editor.render(reopened)[0],corrected)
    assert qa['status']=='PASS'
