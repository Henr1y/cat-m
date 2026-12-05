import orjson

from app import _json_safe


def test_json_safe_converts_nested_non_string_keys() -> None:
    value = {
        "face_bridge": {
            "face_to_step_entity": {0: 764, 1: 765},
            "step_entity_to_faces": {764: [0], 765: [1]},
        }
    }

    converted = _json_safe(value)

    assert converted["face_bridge"]["face_to_step_entity"] == {
        "0": 764,
        "1": 765,
    }
    assert converted["face_bridge"]["step_entity_to_faces"] == {
        "764": [0],
        "765": [1],
    }
    orjson.dumps(converted)
