#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from sensor_msgs.msg import JointState

from builtin_interfaces.msg import Duration
from control_msgs.msg import JointJog

JOINT_NAMES = [
    "left_leg_1", "left_leg_2", "left_leg_3", "left_leg_4",
    "right_leg_1", "right_leg_2", "right_leg_3", "right_leg_4"
]

class TitaActionController(Node):
    def __init__(self):
        super().__init__("tita_action_controller")

        self.joint_targets = [0.0] * len(JOINT_NAMES)
        self.joint_state = [0.0] * (len(JOINT_NAMES) * 2)

        # Subscribe to RL agent actions
        self.create_subscription(
            Float32MultiArray,
            "/tita/actions",
            self.action_callback,
            10
        )

        # Subscribe to Gazebo joint states
        self.create_subscription(
            JointState,
            "/joint_states",
            self.joint_state_callback,
            10
        )

        # Publisher for ros2_control position jog commands
        self.joint_command_pub = self.create_publisher(
            JointJog, "/position_controllers/joint_jog", 10
        )

        # State publisher for RL environment
        self.state_pub = self.create_publisher(
            Float32MultiArray, "/tita/state", 10
        )

        timer_period = 0.02  # 50Hz control loop
        self.create_timer(timer_period, self.loop)

        self.get_logger().info("TITA Action Controller ready.")

    def action_callback(self, msg):
        # Store latest RL actions
        self.joint_targets = list(msg.data)

    def joint_state_callback(self, msg):
        # Extract only our robot’s joints in correct order
        pos = []
        vel = []

        for j in JOINT_NAMES:
            idx = msg.name.index(j) if j in msg.name else -1
            if idx == -1:
                pos.append(0.0)
                vel.append(0.0)
            else:
                pos.append(msg.position[idx])
                vel.append(msg.velocity[idx] if idx < len(msg.velocity) else 0.0)

        self.joint_state = pos + vel

    def loop(self):
        # Send command to ros2_control
        cmd = JointJog()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.duration = Duration(sec=0, nanosec=20000000)  # 20ms

        for i, jn in enumerate(JOINT_NAMES):
            cmd.joint_names.append(jn)
            cmd.displacements.append(self.joint_targets[i])
            cmd.velocities.append(0.0)

        self.joint_command_pub.publish(cmd)

        # Publish state for RL
        state = Float32MultiArray()
        state.data = self.joint_state
        self.state_pub.publish(state)


def main(args=None):
    rclpy.init(args=args)
    node = TitaActionController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
