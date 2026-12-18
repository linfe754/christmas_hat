import hashlib

import numpy as np
import pytest
from PIL import Image

import christmas_hats.editor as editor
from christmas_hats.placement import Placement


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(editor, 'ROOT', tmp_path)
    (tmp_path / 'assets').mkdir()
    for style in editor.STYLES.values():
        Image.new('RGBA', (30, 30), (200, 20, 20, 200)).save(tmp_path / 'assets' / style.filename)
    source = tmp_path / 'source.jpg'
    source.write_bytes(b'unchanging source fixture')
    rgb = np.random.default_rng(4).integers(0, 256, (100, 120, 3), dtype=np.uint8)
    mask = np.zeros((100, 120), dtype=bool)
    mask[50:90, 30:90] = True
    placement = Placement(60, 45, 40)
    return editor.EditorSession(rgb, mask, [placement], [placement], [True],
                                source, hashlib.sha256(source.read_bytes()).hexdigest())


def test_manual_move_into_protection_is_clipped_and_export_still_preserves_pixels(session):
    before = session.original.copy()
    editor.update_hat(session, 0, 60, 70, 40, 12, True)
    edited, allowed, qa = editor.render(session)
    assert qa['status'] == 'PASS'
    assert qa['clipped_accessory_pixels'] > 0
    assert np.array_equal(edited[session.protection], before[session.protection])
    assert np.array_equal(session.original, before)
    path, report = editor.save(session)
    assert report['png_reload_status'] == 'PASS'
    assert np.array_equal(np.array(Image.open(path)), edited)


def test_disabling_hat_restores_exact_original(session):
    session.enabled[0] = False
    edited, allowed, qa = editor.render(session)
    assert np.array_equal(edited, session.original)
    assert not allowed.any()
    assert qa['accessories_added'] == 0


def test_export_blocks_changed_source(session):
    session.source_path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='source file has changed'):
        editor.save(session)


def test_person_changes_do_not_mutate_defaults(session):
    initial = session.defaults[0]
    editor.update_hat(session, 0, 80, 40, 45, 15, True)
    assert session.defaults[0] == initial
    assert session.placements[0] != initial


def test_all_styles_preserve_masks_and_export_style_metadata(session):
    import json
    for style_id in editor.STYLES:
        editor.update_hat(session, 0, 60, 60, 40, 15, True, style_id)
        edited, allowed, qa = editor.render(session)
        assert qa['status'] == 'PASS'
        assert np.array_equal(edited[session.protection], session.original[session.protection])
        assert np.array_equal(edited[~allowed], session.original[~allowed])
    path, qa = editor.save(session)
    saved = json.loads((path.parent/'placements.json').read_text())
    assert saved[0]['style'] == session.styles[0]


def test_invalid_style_does_not_change_session(session):
    initial = session.placements.copy()
    with pytest.raises(ValueError, match='Unknown hat style'):
        editor.update_hat(session, 0, 60, 60, 40, 15, True, '../missing')
    assert session.placements == initial


def test_mixed_styles_are_varied_reproducible_and_preserve_source(session):
    import copy
    a, b = copy.deepcopy(session), copy.deepcopy(session)
    a.defaults = a.defaults*7
    a.placements = a.placements*7
    a.enabled = a.enabled*7
    b = copy.deepcopy(a)
    editor.mix_styles(a, seed=4)
    editor.mix_styles(b, seed=4)
    assert len(set(a.styles)) == min(len(a.placements), len(editor.STYLES))
    assert a.styles == b.styles
    assert a.placements == b.placements
    assert np.array_equal(a.original, session.original)
    assert np.array_equal(a.protection, session.protection)


def test_default_hats_are_varied_without_green_and_reset_is_repeatable(session):
    session.defaults *= 7
    session.placements *= 7
    session.enabled *= 7
    editor.reset_hats(session)
    initial_styles = session.styles.copy()
    initial_placements = session.placements.copy()
    assert len(set(initial_styles)) == min(7,len(editor.STYLES))
    assert 'green' not in editor.STYLES
    assert 'green' not in initial_styles
    session.styles[0] = 'classic'
    session.enabled[0] = False
    editor.reset_hats(session)
    assert session.styles == initial_styles
    assert session.placements == initial_placements
    assert all(session.enabled)

def test_reset_preserves_refined_saved_styles_and_positions(session):
    session.default_styles = ['velvet']
    session.styles = ['classic']
    session.placements = [Placement(90, 20, 20)]
    editor.reset_hats(session)
    assert session.styles == ['velvet']
    assert session.placements == session.defaults

def test_layer_order_can_put_person_one_in_front(session, monkeypatch):
    session.placements *= 2
    session.enabled *= 2
    session.styles = ['classic','soft_red']
    colors = {'classic':(255,0,0,255),'soft_red':(0,0,255,255)}
    monkeypatch.setattr(editor,'load_asset',lambda root,key: Image.new('RGBA',(30,30),colors[key]))
    session.layer_order=[1,0]
    red_front,_,qa=editor.render(session)
    assert qa['status']=='PASS'
    assert tuple(red_front[35,60]) == (255,0,0)
    session.layer_order=[0,1]
    blue_front,_,_=editor.render(session)
    assert tuple(blue_front[35,60]) == (0,0,255)


def test_invalid_layer_order_is_rejected(session):
    session.layer_order=[0,0]
    with pytest.raises(ValueError,match='Layer order'):
        editor.render(session)

def test_contact_shadow_does_not_count_as_an_extra_accessory(session, monkeypatch):
    from dataclasses import asdict
    image=np.zeros((50,50,4),dtype=np.uint8)
    image[5:45,3:47]=[190,20,20,255]
    image[30:45,3:47]=[235,230,220,255]
    monkeypatch.setattr(editor,'load_asset',lambda root,key:Image.fromarray(image))
    session.original[:]=[40,35,30]
    session.head_fits=[{'style':'classic','curve':[[40,42],[60,40],[80,42]],
                       'reference':asdict(session.placements[0]),'finish':True}]
    _,_,qa=editor.render(session)
    assert qa['accessories_added']==1
    assert qa['status']=='PASS'
