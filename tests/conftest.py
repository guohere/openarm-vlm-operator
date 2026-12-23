import openarm_op  # noqa: F401  (sets MUJOCO_GL before any test imports mujoco)
import pytest

from openarm_op.control.primitives import Primitives
from openarm_op.env.openarm_scene import OpenArmScene


@pytest.fixture(scope="session")
def scene():
    scene = OpenArmScene()
    yield scene
    scene.close()


@pytest.fixture
def robot(scene):
    """Arm at home, gripper open, table empty."""
    return Primitives(scene)
