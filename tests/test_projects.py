import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from christmas_hats import editor, projects
from christmas_hats.placement import Placement


@pytest.fixture
def project_scene(tmp_path, monkeypatch):
    monkeypatch.setattr(editor,'ROOT',tmp_path)
    (tmp_path/'assets').mkdir()
    for style in editor.STYLES.values():
        Image.new('RGBA',(30,30),(200,20,20,210)).save(tmp_path/'assets'/style.filename)
    original=np.random.default_rng(2).integers(0,256,(80,100,3),dtype=np.uint8)
    source=tmp_path/'original-source.png';Image.fromarray(original).save(source)
    mask=np.zeros((80,100),dtype=bool);mask[45:75,25:75]=True
    p=Placement(50,40,35)
    session=editor.EditorSession(original,mask,[p],[p],[True],source,hashlib.sha256(source.read_bytes()).hexdigest())
    session.styles=['classic'];session.layer_order=[0]
    return session,tmp_path


def test_project_reopens_exactly_and_uses_frozen_assets(project_scene):
    session,root=project_scene
    before,_,_=editor.render(session)
    manifest=projects.save_project(session,'Approved team photo')
    Image.new('RGBA',(30,30),(0,255,0,255)).save(root/'assets'/editor.STYLES['classic'].filename)
    session.source_path.write_bytes(b'original moved or replaced')
    reopened=projects.load_project(manifest)
    after,_,qa=editor.render(reopened)
    assert np.array_equal(before,after)
    assert np.array_equal(reopened.protection,session.protection)
    assert reopened.layer_order==session.layer_order
    assert qa['status']=='PASS'
    assert reopened.source_path.parent==manifest.parent
    assert not reopened.original.flags.writeable
    projects.remember_project(manifest)
    assert projects.recent_manifest()==manifest
    assert projects.choices()[0][1]==manifest.parent.name


def test_project_preserves_hidden_hats_and_reset_checkpoint(project_scene):
    session,_=project_scene
    session.enabled[0]=False
    manifest=projects.save_project(session,'No hat')
    reopened=projects.load_project(manifest)
    assert reopened.enabled==[False]
    reopened.enabled[0]=True
    editor.reset_hats(reopened)
    assert reopened.enabled==[False]
    image,_,_=editor.render(reopened)
    assert np.array_equal(image,reopened.original)


def test_changed_project_file_is_rejected(project_scene):
    session,_=project_scene
    manifest=projects.save_project(session,'Check hashes')
    (manifest.parent/'protection.png').write_bytes(b'changed')
    with pytest.raises(ValueError,match='missing or changed'):
        projects.load_project(manifest)


def test_changed_settings_must_reproduce_saved_png(project_scene):
    session,_=project_scene
    manifest=projects.save_project(session,'Check settings')
    data=json.loads(manifest.read_text());data['placements'][0]['center_x']+=15
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='reproduce'):
        projects.load_project(manifest)


def test_project_paths_cannot_escape_its_folder(project_scene):
    session,_=project_scene
    manifest=projects.save_project(session,'Check paths')
    data=json.loads(manifest.read_text());data['files']['../outside.txt']='bad'
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='inside the project folder'):
        projects.load_project(manifest)
