from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'lf_leader_ctrl'

setup(
    name=package_name,
    version='0.0.1',
    # find_packages: installs controllers/, common/, followers/, ... (not only with --symlink-install)
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'rviz'),
            glob('rviz/*.rviz')),  
        (os.path.join('share', package_name, 'worlds'),
            glob('worlds/*.world')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='zee7615',
    maintainer_email='zee7615@todo.todo',
    description='ROS 2 leader-follower formation and leader-only APF controller package',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'lemniscate_leader = lf_leader_ctrl.leaders.lemniscate_leader:main',
            'circle_leader = lf_leader_ctrl.leaders.circle_leader:main',
            'formation_leader = lf_leader_ctrl.leaders.formation_leader:main',
            'lemniscate_leader_apf = lf_leader_ctrl.leaders.lemniscate_leader_apf:main',            
            'lemniscate_leader_column = lf_leader_ctrl.leaders.lemniscate_leader_column:main',
            'lemniscate_leader_row = lf_leader_ctrl.leaders.lemniscate_leader_row:main',
            'vshape_follower = lf_leader_ctrl.followers.vshape_follower:main',
            'column_follower = lf_leader_ctrl.followers.column_follower:main',
            'row_follower = lf_leader_ctrl.followers.row_follower:main',
            'world_obstacles_publisher = lf_leader_ctrl.visualization.world_obstacles_publisher:main',
            'performance_logger = lf_leader_ctrl.evaluation.performance_logger:main',
            'performance_plotter = lf_leader_ctrl.evaluation.performance_plotter:main',
            'formation_supervisor = lf_leader_ctrl.supervisor.formation_supervisor:main',            
        ],
    },
)
