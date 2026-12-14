from scripts.reproduce import STAGES, selected_stages


def test_stage_order_and_tracks():
    names = [stage.name for stage in STAGES]
    assert len(names) == len(set(names))
    assert names.index("umons_train_v2") < names.index("umons_verify_v2")
    assert names.index("ui_train_ridge") < names.index("ui_finalize") < names.index("ui_verify")
    assert all(stage.track == "umons" for stage in selected_stages("umons", None, None, None))
    assert all(stage.track == "ui-prmd" for stage in selected_stages("ui-prmd", None, None, None))


def test_select_single_stage_and_range():
    assert [stage.name for stage in selected_stages("ui-prmd", None, None, "ui_verify")] == ["ui_verify"]
    selection = selected_stages("umons", "umons_feature_bank", "umons_verify_v2", None)
    assert selection[0].name == "umons_feature_bank"
    assert selection[-1].name == "umons_verify_v2"
