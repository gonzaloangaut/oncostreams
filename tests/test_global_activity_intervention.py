#!/usr/bin/env python3
"""Small numerical/format smoke test; run in the patched simulator environment."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import numpy as np
from tumorsphere.core.activity_intervention import configure_global_activity
from tumorsphere.core.forces import Anisotropic_Grosmann
from tumorsphere.core.interaction_batch_numba import _vectorized_compiled_noise_postprocess
from tumorsphere.core.mechanical_output import BinaryOutput_mechanical_parameters


def culture():
    # No force calculation: isolate the postprocessing at a fixed geometry.
    force = Anisotropic_Grosmann.__new__(Anisotropic_Grosmann)
    force.shrinking = True
    force.translational_noise_enabled = False
    force.rotational_noise_enabled = False
    return NS(cells=[NS(aspect_ratio=a, is_round=(a == 1), shrink=False, _index=i)
                     for i, a in enumerate([2.7, 2.7, 1.0])],
              output=NS(collect_overlap_statistics=False), force=force,
              cell_speed_max=1.0, aspect_ratio_max=2.7,
              cell_phies=np.zeros(3), nematic_tensors=np.zeros((3, 3, 3)),
              backend='numba', reproduction=False, movement=True,
              active_cell_indexes=np.arange(3), side=10., cell_area=1., delta_t=0.01)


def run(c, mech=None):
    c._mechanical_output = mech
    f = np.array([[-.75, 0., 0.], [-1.25, 0., 0.], [0., 0., 0.]])
    d, phi = _vectorized_compiled_noise_postprocess(
        c, .01, f, np.zeros(3), np.ones((3, 3)), np.zeros((3, 3)),
        np.zeros(3), np.empty(0))
    return d, phi, np.array([x.shrink for x in c.cells])


def main():
    legacy = run(culture())
    for alpha, beta in [(1, 1), (.5, 1), (0, 1), (1, .5), (.5, .5)]:
        c = culture()
        c.cells[0].shrink = True
        configure_global_activity(c, alpha, beta)
        assert c.cells[0].shrink  # pending flag must remain untouched
        d, phi, flag = run(c)
        np.testing.assert_allclose(d[:, 0], .01*np.array([alpha-.75, alpha-1.25, 0.]))
        np.testing.assert_array_equal(flag, [beta <= .75, True, False])
        np.testing.assert_array_equal(phi, legacy[1])
        if (alpha, beta) == (1, 1):
            for a, b in zip((d, phi, flag), legacy):
                np.testing.assert_array_equal(a, b)
        print('PASS dynamics', alpha, beta)

    c = culture()
    c.backend = 'numpy'
    try:
        configure_global_activity(c, 0, 1)
    except ValueError:
        pass
    else:
        raise AssertionError('NumPy intervention was not rejected')

    # Start a new output segment from a known, unperturbed force evaluation.
    with TemporaryDirectory() as tmp:
        c = culture()
        out = BinaryOutput_mechanical_parameters('test', tmp, save_step=1, dtype='float64')
        out._force_step = 5
        out._speed = np.array([1., 1., 0.])
        out._parallel = np.array([-.75, -1.25, 0.])
        out._flags = np.array([False, True, False])
        out._observed = np.ones(3, dtype=bool)
        configure_global_activity(c, 0, .5)
        out.start_segment(c, 5)
        out.record_request(1, True, 0.)
        out.begin_force_step(6)
        run(c, out)
        out.record_culture_state(6, c.cells, np.zeros((3, 3)), c.cell_phies,
                                 c.active_cell_indexes, c.side, c.cell_area)
        out.finish_segment(c, 6)
        with np.load(next(Path(tmp).rglob('mechanics_*.npz')), allow_pickle=False) as data:
            assert int(data['schema_version']) == 2
            np.testing.assert_array_equal(data['reference_speed'], [[1, 1, 0]])
            np.testing.assert_array_equal(data['active_speed'], [[0, 0, 0]])
            np.testing.assert_array_equal(data['threshold_speed'], [[.5, .5, 0]])
            np.testing.assert_array_equal(data['shrinking_flag'], [[True, True, False]])
            assert data['requests'][0]['source_alpha'] == 1
            assert data['requests'][0]['source_beta'] == 1
        print('PASS version 2 mechanics and pre-intervention request')

def test_global_activity_intervention():
    main()
    
if __name__ == '__main__':
    main()
