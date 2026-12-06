"""Start the robot stack for a manual mapping session."""

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    """Compose hardware bringup, SLAM, and the optional visualization bridge."""
    stack_share = get_package_share_directory('f1tenth_stack')
    localization_share = get_package_share_directory('localization')
    return LaunchDescription([
        DeclareLaunchArgument(
            'foxglove', default_value='false', description='Start the Foxglove bridge.',
        ),
        DeclareLaunchArgument(
            'joy_config',
            default_value=PathJoinSubstitution([stack_share, 'config', 'joy_teleop.yaml']),
            description='Joystick configuration for hardware bringup.',
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(f'{stack_share}/launch/bringup_launch.py'),
            launch_arguments={'joy_config': LaunchConfiguration('joy_config')}.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(f'{localization_share}/launch/mapping.launch.py'),
            launch_arguments={
                'mode': 'mapping', 'enable_rviz': 'false', 'enable_navigation': 'false',
            }.items(),
        ),
        Node(
            package='foxglove_bridge', executable='foxglove_bridge',
            condition=IfCondition(LaunchConfiguration('foxglove')),
            parameters=[{'address': '127.0.0.1', 'port': 8765}],
        ),
    ])
