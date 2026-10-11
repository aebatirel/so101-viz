import os
from glob import glob

from setuptools import setup

package_name = 'arm4r_gazebo'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Roman',
    maintainer_email='roman@example.com',
    description='4R arm on a planar base, ported to ROS 2 Humble + Gazebo Classic.',
    license='MIT',
    tests_require=['pytest'],
    scripts=['scripts/trajectory_controller.py'],
    entry_points={
        'console_scripts': [
            'plan_offline = arm4r_gazebo.plan_offline:main',
            'urdf_tools = arm4r_gazebo.urdf_tools:main',
            'gazebo_gif = arm4r_gazebo.gazebo_gif:main',
        ],
    },
)
