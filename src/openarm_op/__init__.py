"""openarm-vlm-operator: a VLM operating an OpenArm V1 through tools."""

import os
import sys

# MuJoCo picks its OpenGL backend when it is first imported, so this has to run before
# that. Set MUJOCO_GL=osmesa for software rendering on a machine without EGL.
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
