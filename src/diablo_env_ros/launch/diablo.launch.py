import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch.conditions import IfCondition
from ament_index_python.packages import get_package_share_directory
from launch.launch_description_sources import PythonLaunchDescriptionSource

def generate_launch_description():

    # -------------------------
    # Paths
    # -------------------------

    pkg_share = get_package_share_directory("diablo_env_ros")
    xacro_file = os.path.join(pkg_share, "urdf", "robot.xacro")
    rviz_config_file = os.path.join(pkg_share, "rviz", "rviz.rviz")
    bridge_config = os.path.join(pkg_share, "config", "gazebo_bridge.yaml")
    world_file = os.path.join(pkg_share, "worlds", "world.sdf")


    gazebo_launch = os.path.join(
        get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py"
    )

    # -------------------------
    # Robot State Publisher
    # -------------------------
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="both",
        parameters=[
            {"robot_description": Command(["xacro ", xacro_file])},
            {"use_sim_time": True}
        ],
    )

    # -------------------------
    # Gazebo with world
    # -------------------------
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gazebo_launch),
        launch_arguments={"gz_args": f"-r -v 4  {world_file}"}.items()
    )

    # -------------------------
    # Spawn Robot in Gazebo
    # -------------------------
    gazebo_spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        name="spawn_cart_pole",
        arguments=["-name", "diablo", "-topic", "robot_description","-z","0.5","-R","0.0","-P","0.0","-Y","0.0"],
        output="screen",

    )
    

    # -------------------------
    # ROS-Gazebo Bridge
    # -------------------------
    gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="ign_bridge",
        ros_arguments=["-p", f"config_file:={bridge_config}"
                    #    "/effort_cmd@std_msgs/msgs/Float64@gz.msgs.Double",
        ],
        output="screen",
    )


    # -------------------------
    # RViz
    # -------------------------
    rviz_launch_arg = DeclareLaunchArgument(
        "rviz", default_value="true", description="Open RViz."
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_config_file],
        condition=IfCondition(LaunchConfiguration("rviz")),
        parameters=[{"use_sim_time": True}],
    )

    # -------------------------
    # Custom Controller Node
    # -------------------------
    tita_action_controller = Node(
        package="diablo_env_ros",
        executable="tita_action_controller",
        output="screen",
    )

    # -------------------------
    # Launch Description
    # -------------------------
    return LaunchDescription(
        [
            robot_state_publisher,
            gazebo,
            gazebo_spawn_robot,
            gz_bridge,
            rviz_launch_arg,
            rviz_node,
            tita_action_controller,
        ]
    )
