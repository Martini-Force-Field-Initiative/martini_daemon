"""Test the class PeriodicBox."""

from itertools import combinations

import mdtraj
import numpy as np
import pytest

from martini_daemon import PeriodicBox

boxes = [
    PeriodicBox.cubic(10.0),
    PeriodicBox.orthogonal(5.0, 7.0, 9.0),
    PeriodicBox.orthogonal(2.0, 5.0, 9.0),
    PeriodicBox([10.0, 0.0, 0.0], [2.4, 10.0, 0.0], [2.4, -4.0, 10.0]),
    PeriodicBox([10.0, 0.0, 0.0], [-4.0, 10.0, 0.0], [-4.0, -4.0, 10.0]),
    PeriodicBox([10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [2.0, 4.0, 10.0]),
    PeriodicBox([10.0, 0.0, 0.0], [0.0, 5.0, 0.0], [2.0, 2.0, 2.0]),
]


@pytest.mark.parametrize("pbc", boxes)
def test_distances(pbc: PeriodicBox) -> None:
    """Test PeriodicBox.distance() and PeriodicBox.distance_squared()."""
    n_atoms = 100
    xyz = np.random.rand(n_atoms * 3).reshape((1, n_atoms, 3)) * 100.0 - 50.0
    traj = mdtraj.Trajectory(xyz, None)
    traj.unitcell_vectors = np.array([[pbc.a, pbc.b, pbc.c]])

    pairs = list(combinations(range(n_atoms), 2))
    dist_ref = mdtraj.compute_distances(traj, pairs)[0]
    dists = np.zeros_like(dist_ref)
    for idx, (i, j) in enumerate(pairs):
        dists[idx] = pbc.distance(xyz[0, i], xyz[0, j])
    assert np.allclose(dist_ref, dists, atol=1e-3)


@pytest.mark.parametrize("pbc", boxes)
def test_move_to(pbc: PeriodicBox) -> None:
    """Test PeriodicBox.move_to()."""
    n_atoms = 100
    xyz = np.random.rand(n_atoms * 3).reshape((1, n_atoms, 3)) * 100.0 - 50.0
    traj = mdtraj.Trajectory(xyz, None)
    traj.unitcell_vectors = np.array([[pbc.a, pbc.b, pbc.c]])
    pairs = list(combinations(range(n_atoms), 2))
    dist_ref = mdtraj.compute_distances(traj, pairs)[0]
    moved = np.array([pbc.move_to(xyz[0, i], xyz[0, j]) for i, j in pairs])
    dists = np.linalg.norm(xyz[0, [i for i, _ in pairs]] - moved, axis=1)
    assert np.allclose(dist_ref, dists, atol=1e-3)


@pytest.mark.parametrize("pbc", boxes)
def test_angles(pbc: PeriodicBox) -> None:
    """Test PeriodicBox.angle() and PeriodicBox.cos_angle()."""
    n_atoms = 50
    xyz = np.random.rand(n_atoms * 3).reshape((1, n_atoms, 3)) * 100.0 - 50.0
    traj = mdtraj.Trajectory(xyz, None)
    traj.unitcell_vectors = np.array([[pbc.a, pbc.b, pbc.c]])

    triplets = list(combinations(range(n_atoms), 3))
    angle_ref = mdtraj.compute_angles(traj, triplets)[0]
    angles = np.zeros_like(angle_ref)
    for idx, (i, j, k) in enumerate(triplets):
        angles[idx] = pbc.angle(xyz[0, i], xyz[0, j], xyz[0, k])
    assert np.allclose(angle_ref, angles, atol=1e-3)


@pytest.mark.parametrize("pbc", boxes)
def test_dihedrals(pbc: PeriodicBox) -> None:
    """Test PeriodicBox.dihedral()."""
    n_atoms = 10
    xyz = np.random.rand(n_atoms * 3).reshape((1, n_atoms, 3)) * 100.0 - 50.0
    traj = mdtraj.Trajectory(xyz, None)
    # mdtraj raises a performance warning if not f32
    traj.unitcell_vectors = np.array([[pbc.a, pbc.b, pbc.c]], dtype=np.float32)
    quartets = list(combinations(range(n_atoms), 4))
    angle_ref = mdtraj.compute_dihedrals(traj, quartets)[0]
    angles = np.zeros_like(angle_ref)
    for idx, (i, j, k, L) in enumerate(quartets):
        angles[idx] = pbc.dihedral(xyz[0, i], xyz[0, j], xyz[0, k], xyz[0, L])
    diff = np.abs(angle_ref - angles)
    diff = np.minimum(diff, 2 * np.pi - diff)
    # looser tolerance (only 0.01 radians)
    assert np.max(diff) < 1e-2


@pytest.mark.parametrize("pbc", boxes)
def test_move_within(pbc: PeriodicBox) -> None:
    """Test PeriodicBox.move_within()."""
    n_atoms = 100
    xyz = np.random.rand(n_atoms * 3).reshape((1, n_atoms, 3)) * 100.0 - 50.0
    traj = mdtraj.Trajectory(xyz, None)
    traj.unitcell_vectors = np.array([[pbc.a, pbc.b, pbc.c]])
    for i in range(n_atoms):
        within = pbc.move_within(xyz[0, i])
        assert 0 < within[0] < pbc.a[0]
        assert 0 < within[1] < pbc.b[1]
        assert 0 < within[2] < pbc.c[2]


@pytest.mark.parametrize("pbc", boxes)
def test_which_atoms_within_distance(pbc: PeriodicBox) -> None:
    """Test PeriodicBox.which_atoms_within_distance()."""
    n_atoms = 50000
    r = 0.5

    atoms = np.random.rand(n_atoms * 3).reshape((n_atoms, 3)) * 10.0

    slow = set()
    for i, atom in enumerate(atoms):
        if pbc.distance(atom, atoms[0]) < r:
            slow.add(i)

    fast = pbc.which_atoms_within_distance(atoms, {0}, r)

    assert fast == slow, (
        "Test which atoms within distance fail.\n"
        + f"Set slow size: {len(slow)}, set fast size: {len(fast)}\n"
        + f"Diff slow-fast: {slow - fast}\n"
        + f"Diff fast-slow: {fast - slow}\n"
    )


@pytest.mark.parametrize("pbc", boxes)
def test_which_atoms_within_distance_multiple(pbc: PeriodicBox) -> None:
    """Test PeriodicBox.which_atoms_within_distance() with multiple atoms."""
    n_atoms = 50000
    r = 0.5

    atoms = np.random.rand(n_atoms * 3).reshape((n_atoms, 3)) * 5.0

    selection = set(np.random.randint(n_atoms, size=10))

    slow = set()
    for i, atom in enumerate(atoms):
        for s in selection:
            if pbc.distance(atom, atoms[s]) < r:
                slow.add(i)
                break

    fast = pbc.which_atoms_within_distance(atoms, selection, r)

    assert fast == slow
