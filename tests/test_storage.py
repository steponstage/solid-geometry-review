from core.storage import get_attempts, record_attempt


def test_empty_database_returns_empty_frame(db_path):
    frame = get_attempts(db_path)
    assert frame.empty
    assert list(frame.columns) == [
        "id",
        "created_at",
        "preset_id",
        "actual_sides",
        "actual_shape",
        "guess_sides",
        "correct",
    ]


def test_record_and_read_attempts(db_path):
    first_id = record_attempt(6, 5, "正六边形", "hexagon_mid", db_path)
    record_attempt(4, 4, "正方形", "square_face", db_path)

    frame = get_attempts(db_path)
    assert len(frame) == 2
    assert frame.iloc[0]["id"] == first_id + 1
    assert frame.iloc[1]["id"] == first_id
    assert bool(frame.iloc[0]["correct"]) is True
    assert bool(frame.iloc[1]["correct"]) is False
    assert set(frame["preset_id"]) == {"hexagon_mid", "square_face"}
