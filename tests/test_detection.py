from christmas_hats.detection import Face, suppress_duplicates


def test_duplicate_crops_keep_highest_confidence():
    faces = [Face((10, 10, 80, 80), 0.8, ()),
             Face((12, 12, 80, 80), 0.95, ()),
             Face((150, 10, 60, 60), 0.9, ())]
    result = suppress_duplicates(faces)
    assert result == [faces[1], faces[2]]


def test_empty_detections():
    assert suppress_duplicates([]) == []
