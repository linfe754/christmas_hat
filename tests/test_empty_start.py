import pytest
from christmas_hats import ui,editor


def test_empty_checkout_starts_without_personal_outputs(tmp_path,monkeypatch):
 monkeypatch.setattr(ui,'ROOT',tmp_path)
 monkeypatch.setattr(editor,'ROOT',tmp_path)
 values=ui.initialize()
 assert len(values)==13
 assert values[0] is None
 assert 'No local photo' in values[-2]
 assert ui.mask_refresh(None,None,'Selected person',1.5,0,0)[0] is None
 with pytest.raises(Exception,match='Prepare a local photograph'):
  ui.apply(None,0,0,0,1,0,False,'classic')
