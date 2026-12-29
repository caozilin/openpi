import pytest

from openpi.shared import tasktol_real_dataset as real


def test_legacy_metadata():
    real.validate_export_info({"features": real.features(), "fps": real.FPS, **real.export_metadata()})


@pytest.mark.parametrize("replay", [True, False])
def test_paired_metadata(replay):
    fields = real.features()
    info = {"features": fields, "fps": real.FPS, **real.paired_export_metadata(replay=replay)}
    if replay:
        with pytest.raises(ValueError, match="recorded_rotation_tolerance"):
            real.validate_export_info(info)
        fields["recorded_rotation_tolerance"] = fields["rotation_tolerance"]
    real.validate_export_info(info)
    info["tolerance_labels"]["coordinate_convention"] = "fixed_axis_xyz_rpy"
    with pytest.raises(ValueError, match="Incompatible"):
        real.validate_export_info(info)
