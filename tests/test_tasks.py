import numpy as np

from openarm_op.env.tasks import MIN_SPACING, sample_layout


def test_layouts_are_seeded():
    a = sample_layout(np.random.default_rng(7), 3)
    assert a == sample_layout(np.random.default_rng(7), 3)
    assert a != sample_layout(np.random.default_rng(8), 3)


def test_spawns_do_not_overlap():
    for seed in range(200):
        xy = np.array(sample_layout(np.random.default_rng(seed), 3))[:, :2]
        d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)[np.triu_indices(3, 1)]
        assert d.min() >= MIN_SPACING
