from setuptools import find_packages, setup

package_name = 'apriltag_tracker'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='root@todo.todo',
    description='ROS2 camera and AprilTag detection nodes',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
        	'camera_publisher = apriltag_tracker.camera_publisher:main',
		'apriltag_detector = apriltag_tracker.apriltag_detector:main',
		'apriltag_rviz_visualizer = apriltag_tracker.apriltag_rviz_visualizer:main',
                'apriltag_viewer = apriltag_tracker.apriltag_viewer:main',
                'calibrate_camera = camera_calibration.calibrate_camera_realtime:main',
                'vehicle_pose_estimator = vehicle_tracker.vehicle_pose_estimator:main',
	],
    },
)
