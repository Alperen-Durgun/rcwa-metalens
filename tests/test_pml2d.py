"""Non-periodic supercells (rcwa/pml2d.py): the stretched-coordinate RCWA."""
import numpy as np

from rcwa import pml2d, shapes
from rcwa.solver2d import solve_rcwa_2d


def test_without_stretch_it_is_the_periodic_solver():
    e = np.tile(shapes.rasterize("ellipse", (0.28, 0.14), 0.375, 64, n_pillar=2.4, n_bg=1.0, angle=30.0), (3, 3))
    r0 = solve_rcwa_2d(0.633, 0, 0, 1.457 ** 2, 1.0, 1.125, 1.125, [(e, 0.6)], 5, 5, pol=(0., 1.), symmetry=False)
    r1 = pml2d.solve_pml(0.633, 1.457 ** 2, 1.0, 1.125, 1.125, [(e, 0.6)], 5, 5, pml=(0.0, 0.0, 0.0), pol=(0., 1.))
    assert np.abs(r1["ey"] - r0["ty"]).max() < 1e-12 and np.abs(r1["ex"] - r0["tx"]).max() < 1e-12


def test_pml_leaves_a_uniform_slab_unchanged():
    sl = np.full((64, 64), 2.4 ** 2 + 0j)
    ref = solve_rcwa_2d(0.633, 0, 0, 1.457 ** 2, 1.0, 3.0, 3.0, [(sl, 0.3)], 0, 0, pol=(0., 1.))["ty"][0]
    r = pml2d.solve_pml(0.633, 1.457 ** 2, 1.0, 3.0, 3.0, [(sl, 0.3)], 6, 6, pml=(0.6, 0.6, 3.0), pol=(0., 1.))
    assert abs(pml2d.sample(r, [1.5], [1.5])[0, 0] - ref) < 1e-10
    assert abs(pml2d.cell_average(r, 1.0, 1.0, 0.5) - ref) < 1e-10


def test_stretch_profile():
    inv = pml2d.stretch_profile(100, 1.0, 0.2, 3.0)
    assert np.allclose(inv[30:70], 1.0) and np.all(np.imag(inv[:20]) < 0) and abs(inv[0] - inv[-1]) < 1e-12


def test_tan_profile_and_job_spec():
    """The "tan" PML profile: 1 inside, 1/(1 + i a/3) at the PML entrance, 0 at the outer edge;
    the quadratic profile keeps the two-field job form so cached solves stay valid."""
    import pytest
    from rcwa import oda
    inv = pml2d.stretch_profile(512, 3.0, 0.5, 3.0, "tan")
    x = (np.arange(512) + 0.5) * 3.0 / 512
    inside = (x > 0.5) & (x < 2.5)
    assert np.allclose(inv[inside], 1.0) and abs(inv[0]) < 1e-3 and abs(inv[-1]) < 1e-3
    j = int(np.nonzero(x < 0.5)[0][-1])                      # last point inside the PML
    assert abs(inv[j] - 1 / (1 + 1j)) < 0.02
    with pytest.raises(ValueError):
        pml2d.stretch_profile(16, 1.0, 0.2, 3.0, "cubic")
    assert oda._pml_spec(1, 3.0, "quadratic") == (1, 3.0) and oda._pml_spec(1, 3.0, "tan") == (1, 3.0, "tan")
