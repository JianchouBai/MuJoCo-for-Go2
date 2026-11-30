from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/slam'))
from trajectory import compare_saved_map


def test_saved_map_translation_and_yaw_are_not_aligned_away():
    poses=[(t,float(t),0,0,0,0,0,1) for t in (0,2,4)]
    biased=[(t,float(t)+2,0,0,0,0,1,0) for t in (1,3)]
    result=compare_saved_map(poses,biased)
    assert result['paired_samples']==2
    assert result['position_rmse_m']==pytest.approx(2.)
    assert result['yaw_rmse_deg']==pytest.approx(180.)
