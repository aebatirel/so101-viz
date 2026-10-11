"""Shared path resolution for all generated artifacts.

The offline planner writes the plan (npz/csv), the Gazebo model/world and the
animations here, and the runtime controller / launch read them back from the
same directory.  Resolution order:

1. ``$ARM4R_DATA_DIR`` if set -- the container sets this to
   ``/workspace/output`` (host: ``<repo>/output``), a single project-rooted
   directory holding every artifact, including the GIFs;
2. ``<package share>/data`` when the package is installed (colcon);
3. ``<repo>/data`` when running straight from the source tree.
"""

import os


def default_data_dir():
    env = os.environ.get('ARM4R_DATA_DIR')
    if env:
        return os.path.abspath(os.path.expanduser(env))
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('arm4r_gazebo'), 'data')
    except Exception:
        return os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, 'data'))


def scenario_file(scenario, data_dir=None):
    base = data_dir or default_data_dir()
    return os.path.join(base, f'trajectory_{scenario}.npz')
