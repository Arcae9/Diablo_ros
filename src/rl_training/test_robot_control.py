#!/usr/bin/env python3
"""Simple script to test if robot control is working"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState
import time

class TestController(Node):
    def __init__(self):
        super().__init__('test_controller')
        
        # Joint names
        self.joint_names = [
            'joint_left_leg_1', 'joint_right_leg_1',
            'joint_left_leg_2', 'joint_right_leg_2',
            'joint_left_leg_3', 'joint_right_leg_3',
            'joint_left_leg_4', 'joint_right_leg_4'
        ]
        
        # Create publishers
        self.pubs = []
        for name in self.joint_names:
            pub = self.create_publisher(Float64, f'/{name}_effort', 10)
            self.pubs.append(pub)
            self.get_logger().info(f'Created publisher: /{name}_effort')
        
        # Subscribe to joint states to verify control
        self.joint_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_callback, 10)
        
        self.last_positions = None
        
    def joint_callback(self, msg):
        """Monitor joint positions"""
        if self.last_positions is None:
            self.last_positions = list(msg.position)
        else:
            # Check if positions changed
            changed = any(abs(a - b) > 0.001 for a, b in zip(msg.position, self.last_positions))
            if changed:
                self.get_logger().info(f'Joints moving! Positions: {[f"{p:.3f}" for p in msg.position[:4]]}')
            self.last_positions = list(msg.position)
    
    def send_test_command(self, effort_value=5.0):
        """Send a test command to all joints"""
        self.get_logger().info(f'Sending effort command: {effort_value}')
        for pub in self.pubs:
            msg = Float64()
            msg.data = effort_value
            pub.publish(msg)

def main():
    rclpy.init()
    controller = TestController()
    
    print("\n=== Testing Robot Control ===")
    print("Waiting 2 seconds for connections...")
    time.sleep(2)
    
    print("\nSending test command (effort=5.0) for 2 seconds...")
    start_time = time.time()
    while time.time() - start_time < 2.0:
        controller.send_test_command(5.0)
        rclpy.spin_once(controller, timeout_sec=0.05)
    
    print("\nSending zero command...")
    controller.send_test_command(0.0)
    
    print("\nMonitoring joint states for 3 seconds...")
    start_time = time.time()
    while time.time() - start_time < 3.0:
        rclpy.spin_once(controller, timeout_sec=0.1)
    
    print("\nTest complete!")
    controller.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()