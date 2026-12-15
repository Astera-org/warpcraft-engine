from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from tests.render_golden_utils import decode_array,DEPTH_ATOL,DEPTH_RTOL
from tests.terrain_golden_scenes import terrain_trace


@pytest.mark.parametrize('scene',['diamond_lit','globo_weather_flora'])
@pytest.mark.parametrize('exec_mode',[0,pytest.param(1,marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason='requires CUDA'))],ids=['cpu','cuda'])
def test_lit_terrain_weather_and_revisited_edits_match_goldens(scene,exec_mode):
    manifest = json.loads((Path(__file__).parent/'goldens/terrain_render_goldens.json').read_text())
    for (stage,env),expected in zip(terrain_trace(scene,exec_mode),manifest['scenes'][scene],strict=True):
        assert stage == expected['name']
        np.testing.assert_array_equal(env.frame.rgba[0].cpu().numpy(),decode_array(expected['rgba']))
        np.testing.assert_allclose(env.frame.depth[0].cpu().numpy(),decode_array(expected['depth']),
                                   atol=DEPTH_ATOL,rtol=DEPTH_RTOL)
