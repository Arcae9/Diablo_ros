#!/usr/bin/env python3
"""
Reset Robot Service Node
Directly respawns/teleports robot to initial pose using Gazebo services
"""

import rclpy
from rclpy.node import Node
from std_srvs.srv import Empty
from ros_gz_interfaces.srv import DeleteEntity, SpawnEntity
import subprocess
import time


class ResetRobotNode(Node):
    def __init__(self):
        super().__init__('reset_robot_node')
        
        # Create service server that training script will call
        self.reset_service = self.create_service(
            Empty, 
            '/reset_robot', 
            self.reset_callback
        )
        
        self.get_logger().info('Reset Robot Service Ready!')
        self.get_logger().info('Call service: ros2 service call /reset_robot std_srvs/srv/Empty')
        
        # Configuration
        self.robot_name = 'diablo'
        self.world_name = 'empty'  # Change to 'default' if needed
        self.spawn_x = 0.0
        self.spawn_y = 0.0
        self.spawn_z = 0.3
        
        # Detect available services
        self.detect_gazebo_services()
    
    def detect_gazebo_services(self):
        """Detect which Gazebo services are available"""
        self.get_logger().info('Detecting available Gazebo services...')
        
        # Get all services
        service_names = self.get_service_names_and_types()
        
        self.get_logger().info('Relevant services found:')
        for name, types in service_names:
            if any(keyword in name.lower() for keyword in ['pose', 'entity', 'spawn', 'delete', 'model']):
                self.get_logger().info(f'  {name}: {types}')
        
        # Check for common service patterns
        self.has_delete = any('/delete_entity' in name for name, _ in service_names)
        self.has_spawn = any('/spawn_entity' in name for name, _ in service_names)
        
        if self.has_delete and self.has_spawn:
            self.get_logger().info('✓ Found delete and spawn services - will use respawn method')
        else:
            self.get_logger().info('⚠ Will try Gazebo CLI method')
    
    def reset_callback(self, request, response):
        """Handle reset service call - directly teleport robot"""
        self.get_logger().info('=' * 50)
        self.get_logger().info('ROBOT RESET REQUESTED')
        self.get_logger().info('=' * 50)
        
        try:
            # Method 1: Try using gz service command directly
            success = self.reset_using_gz_service()
            
            if success:
                self.get_logger().info('✓ Robot reset successful using gz service')
            else:
                self.get_logger().warn('⚠ gz service failed, trying alternative...')
                self.reset_using_gz_model()
            
        except Exception as e:
            self.get_logger().error(f'Reset failed: {str(e)}')
        
        return response
    
    def reset_using_gz_service(self):
        """Use gz service to set entity pose"""
        try:
            # Use the exact command format that works
            cmd = [
                'gz', 'service',
                '-s', f'/world/{self.world_name}/set_pose',
                '--reqtype', 'gz.msgs.Pose',
                '--reptype', 'gz.msgs.Boolean',
                '--timeout', '2000',
                '--req',
                f"name: '{self.robot_name}', "
                f"position: {{x: {self.spawn_x}, y: {self.spawn_y}, z: {self.spawn_z}}}, "
                f"orientation: {{x: 0, y: 0, z: 0, w: 1}}"
            ]
            
            self.get_logger().info(f'Resetting {self.robot_name} to ({self.spawn_x}, {self.spawn_y}, {self.spawn_z})')
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
            
            if result.returncode == 0:
                self.get_logger().info(f'✓ Robot teleported to initial pose!')
                return True
            else:
                self.get_logger().error(f'Failed: {result.stderr}')
                return False
            
        except subprocess.TimeoutExpired:
            self.get_logger().error('Command timed out')
            return False
        except Exception as e:
            self.get_logger().error(f'Error: {e}')
            return False
    
    def reset_using_gz_model(self):
        """Use gz model command to reset pose"""
        try:
            cmd = [
                'gz', 'model',
                '-m', self.robot_name,
                '-x', str(self.spawn_x),
                '-y', str(self.spawn_y),
                '-z', str(self.spawn_z),
                '-R', '0',  # Roll
                '-P', '0',  # Pitch
                '-Y', '0'   # Yaw
            ]
            
            self.get_logger().info('Trying gz model command...')
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
            
            if result.returncode == 0:
                self.get_logger().info('✓ Success with gz model command')
                return True
            else:
                self.get_logger().error(f'gz model failed: {result.stderr}')
                return False
                
        except Exception as e:
            self.get_logger().error(f'gz model error: {e}')
            return False


def main(args=None):
    rclpy.init(args=args)
    node = ResetRobotNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
"""
Reset Robot Service Node
Provides a service to reset only the robot to its initial pose
Uses ROS2 services to communicate with Gazebo
"""

import rclpy
from rclpy.node import Node
from std_srvs.srv import Empty
from std_msgs.msg import Float64
import time


class ResetRobotNode(Node):
    def __init__(self):
        super().__init__('reset_robot_node')
        
        # Create service server that training script will call
        self.reset_service = self.create_service(
            Empty, 
            '/reset_robot', 
            self.reset_callback
        )
        
        self.get_logger().info('Reset Robot Service Ready!')
        self.get_logger().info('Call service: ros2 service call /reset_robot std_srvs/srv/Empty')
        
        # Configuration
        self.robot_name = 'diablo'
        self.spawn_height = 0.3
        
        # Create publishers to send zero torques to all joints
        self.joint_names = [
            'joint_left_leg_1', 'joint_right_leg_1',
            'joint_left_leg_2', 'joint_right_leg_2',
            'joint_left_leg_3', 'joint_right_leg_3',
            'joint_left_leg_4', 'joint_right_leg_4'
        ]
        
        self.effort_pubs = []
        for joint_name in self.joint_names:
            topic = f'/{joint_name}_effort'
            pub = self.create_publisher(Float64, topic, 10)
            self.effort_pubs.append(pub)
        
        # Try to find Gazebo reset service
        self.find_gazebo_reset_service()
    
    def find_gazebo_reset_service(self):
        """Try to find available Gazebo reset services"""
        # Common service names to try
        service_names = [
            '/world/empty/set_pose',
            '/world/default/set_pose',
            '/gz/set_entity_pose',
            '/gazebo/set_entity_pose',
        ]
        
        self.get_logger().info('Searching for Gazebo reset services...')
        
        # Get list of available services
        available_services = self.get_service_names_and_types()
        
        for service_name, service_types in available_services:
            if 'pose' in service_name.lower():
                self.get_logger().info(f'Found service: {service_name} ({service_types})')
        
        # For now, we'll use the joint effort reset method
        self.get_logger().info('Will reset robot by zeroing joint efforts')
    
    def reset_callback(self, request, response):
        """Handle reset service call"""
        self.get_logger().info('Robot reset request received!')
        
        try:
            # Step 1: Send zero efforts to all joints to release
            self.get_logger().info('Step 1: Zeroing all joint efforts...')
            for pub in self.effort_pubs:
                msg = Float64()
                msg.data = 0.0
                pub.publish(msg)
            
            time.sleep(0.3)
            
            # Step 2: Apply recovery forces to help robot stand upright
            self.get_logger().info('Step 2: Applying recovery forces to extend legs...')
            
            # Apply strong upward forces to extend legs
            recovery_efforts = [
                0.0,    # joint_left_leg_1
                0.0,    # joint_right_leg_1  
                80.0,   # joint_left_leg_2 - extend
                80.0,   # joint_right_leg_2 - extend
                -80.0,  # joint_left_leg_3 - extend
                -80.0,  # joint_right_leg_3 - extend
                50.0,   # joint_left_leg_4 - support
                50.0    # joint_right_leg_4 - support
            ]
            
            for pub, effort in zip(self.effort_pubs, recovery_efforts):
                msg = Float64()
                msg.data = effort
                pub.publish(msg)
            
            # Hold for longer to let robot stabilize
            time.sleep(0.8)
            
            # Step 3: Reduce to gentle holding force
            self.get_logger().info('Step 3: Reducing to holding forces...')
            for pub, effort in zip(self.effort_pubs, recovery_efforts):
                msg = Float64()
                msg.data = effort * 0.3  # 30% of original force
                pub.publish(msg)
            
            time.sleep(0.3)
            
            # Step 4: Zero all efforts and let robot settle
            self.get_logger().info('Step 4: Final zero and settle...')
            for pub in self.effort_pubs:
                msg = Float64()
                msg.data = 0.0
                pub.publish(msg)
            
            time.sleep(0.2)
            
            self.get_logger().info('✓ Robot reset complete!')
            
        except Exception as e:
            self.get_logger().error(f'Error during reset: {str(e)}')
        
        return response


def main(args=None):
    rclpy.init(args=args)
    node = ResetRobotNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
"""
Reset Robot Service Node
Provides a service to reset only the robot to its initial pose
Uses multiple methods to support different Gazebo versions
"""

import rclpy
from rclpy.node import Node
from std_srvs.srv import Empty
import subprocess
import os


class ResetRobotNode(Node):
    def __init__(self):
        super().__init__('reset_robot_node')
        
        # Create service server that training script will call
        self.reset_service = self.create_service(
            Empty, 
            '/reset_robot', 
            self.reset_callback
        )
        
        self.get_logger().info('Reset Robot Service Ready!')
        self.get_logger().info('Call service: ros2 service call /reset_robot std_srvs/srv/Empty')
        
        # Configuration
        self.robot_name = 'diablo'
        self.spawn_height = 0.3
        self.world_name = 'empty'  # Change if your world has a different name
        
        # Check which Gazebo services are available
        self.check_available_services()
    
    def check_available_services(self):
        """Check which Gazebo reset method is available"""
        try:
            # Try to find Gazebo services
            result = subprocess.run(['gz', 'service', '-l'], 
                                  capture_output=True, text=True, timeout=2)
            services = result.stdout
            
            self.get_logger().info('Available Gazebo services:')
            for line in services.split('\n'):
                if 'pose' in line.lower() or 'entity' in line.lower():
                    self.get_logger().info(f'  {line}')
            
        except Exception as e:
            self.get_logger().warn(f'Could not check Gazebo services: {e}')
    
    def reset_callback(self, request, response):
        """Handle reset service call - resets robot using Gazebo CLI"""
        self.get_logger().info('Robot reset request received!')
        
        try:
            # Method 1: Use Gazebo CLI to set pose directly
            cmd = [
                'gz', 'service',
                '-s', f'/world/{self.world_name}/set_pose',
                '--reqtype', 'gz.msgs.Pose',
                '--reptype', 'gz.msgs.Boolean',
                '--timeout', '1000',
                '--req',
                f'name: "{self.robot_name}" '
                f'position: {{x: 0.0, y: 0.0, z: {self.spawn_height}}} '
                f'orientation: {{x: 0.0, y: 0.0, z: 0.0, w: 1.0}}'
            ]
            
            self.get_logger().info(f'Attempting to reset {self.robot_name}...')
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
            
            if result.returncode == 0:
                self.get_logger().info(f'Robot {self.robot_name} reset successfully!')
            else:
                self.get_logger().error(f'Reset failed: {result.stderr}')
                self.get_logger().info('Trying alternative method...')
                self.try_alternative_reset()
                
        except subprocess.TimeoutExpired:
            self.get_logger().error('Reset command timed out')
            self.try_alternative_reset()
        except Exception as e:
            self.get_logger().error(f'Error during reset: {str(e)}')
            self.try_alternative_reset()
        
        return response
    
    def try_alternative_reset(self):
        """Try alternative reset methods"""
        try:
            # Alternative: Try with 'model' instead of entity name
            cmd = [
                'gz', 'model',
                '-m', self.robot_name,
                '-x', '0',
                '-y', '0', 
                '-z', str(self.spawn_height),
                '-R', '0',
                '-P', '0',
                '-Y', '0'
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
            
            if result.returncode == 0:
                self.get_logger().info('Robot reset using alternative method!')
            else:
                self.get_logger().error(f'Alternative method failed: {result.stderr}')
                
        except Exception as e:
            self.get_logger().error(f'Alternative reset also failed: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = ResetRobotNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
"""
Reset Robot Service Node
Provides a service to reset only the robot (not entire world) to its initial pose
"""

import rclpy
from rclpy.node import Node
from std_srvs.srv import Empty
from ros_gz_interfaces.srv import SetEntityPose
from geometry_msgs.msg import Pose
import time


class ResetRobotNode(Node):
    def __init__(self):
        super().__init__('reset_robot_node')
        
        # Create service server that training script will call
        self.reset_service = self.create_service(
            Empty, 
            '/reset_robot', 
            self.reset_callback
        )
        
        # Create client to Gazebo's set_pose service (only resets robot pose)
        self.gz_reset_client = self.create_client(
            SetEntityPose, 
            '/world/empty/set_pose'  # Change 'empty' to your world name if different
        )
        
        # Wait for Gazebo service
        self.get_logger().info('Waiting for Gazebo set_pose service...')
        while not self.gz_reset_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Gazebo service not available, waiting...')
        
        self.get_logger().info('Reset Robot Service Ready!')
        self.get_logger().info('Call service: ros2 service call /reset_robot std_srvs/srv/Empty')
        
        # Configuration - customize these as needed
        self.robot_name = 'diablo'
        self.spawn_height = 0.3  # Height above ground
        self.spawn_position = [0.0, 0.0, self.spawn_height]  # x, y, z
        self.spawn_orientation = [0.0, 0.0, 0.0, 1.0]  # x, y, z, w (upright)
        
        # Optional: Add randomization for more robust training
        self.randomize_spawn = False  # Set to True for varied initial conditions
        self.position_noise = 0.1  # meters
        self.orientation_noise = 0.1  # radians
    
    def reset_callback(self, request, response):
        """Handle reset service call - resets only the robot"""
        self.get_logger().info('Robot reset request received!')
        
        try:
            # Create pose reset request
            pose_request = SetEntityPose.Request()
            pose_request.entity.name = self.robot_name
            pose_request.entity.type = 1  # MODEL type
            
            # Optionally randomize spawn position/orientation
            if self.randomize_spawn:
                import numpy as np
                pos_noise = np.random.uniform(-self.position_noise, self.position_noise, 3)
                pos_noise[2] = 0  # Don't randomize height
                
                # Small random tilt for robustness
                roll = np.random.uniform(-self.orientation_noise, self.orientation_noise)
                pitch = np.random.uniform(-self.orientation_noise, self.orientation_noise)
                
                # Convert to quaternion (simplified for small angles)
                pose_request.pose.position.x = self.spawn_position[0] + pos_noise[0]
                pose_request.pose.position.y = self.spawn_position[1] + pos_noise[1]
                pose_request.pose.position.z = self.spawn_position[2]
                
                # Approximate quaternion for small rotations
                pose_request.pose.orientation.x = roll / 2
                pose_request.pose.orientation.y = pitch / 2
                pose_request.pose.orientation.z = 0.0
                pose_request.pose.orientation.w = 1.0
            else:
                # Fixed spawn position
                pose_request.pose.position.x = self.spawn_position[0]
                pose_request.pose.position.y = self.spawn_position[1]
                pose_request.pose.position.z = self.spawn_position[2]
                
                # Upright orientation
                pose_request.pose.orientation.x = self.spawn_orientation[0]
                pose_request.pose.orientation.y = self.spawn_orientation[1]
                pose_request.pose.orientation.z = self.spawn_orientation[2]
                pose_request.pose.orientation.w = self.spawn_orientation[3]
            
            # Call Gazebo service to reset robot pose
            future = self.gz_reset_client.call_async(pose_request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
            
            if future.result() is not None:
                self.get_logger().info(f'Robot {self.robot_name} reset to initial pose!')
            else:
                self.get_logger().error('Failed to reset robot pose')
            
        except Exception as e:
            self.get_logger().error(f'Error during robot reset: {str(e)}')
        
        return response


def main(args=None):
    rclpy.init(args=args)
    node = ResetRobotNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
"""
Reset World Service Node
Provides a service to reset the robot to its initial pose in Gazebo
"""

import rclpy
from rclpy.node import Node
from std_srvs.srv import Empty
from ros_gz_interfaces.srv import SetEntityPose
from geometry_msgs.msg import Pose
import time


class ResetWorldNode(Node):
    def __init__(self):
        super().__init__('reset_world_node')
        
        # Create service server that training script will call
        self.reset_service = self.create_service(
            Empty, 
            '/reset_simulation', 
            self.reset_callback
        )
        
        # Create client to Gazebo's set_pose service
        self.gz_reset_client = self.create_client(
            SetEntityPose, 
            '/world/empty/set_pose'
        )
        
        # Wait for Gazebo service
        self.get_logger().info('Waiting for Gazebo set_pose service...')
        while not self.gz_reset_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Gazebo service not available, waiting...')
        
        self.get_logger().info('Reset World Service Ready!')
        self.get_logger().info('Call service: ros2 service call /reset_simulation std_srvs/srv/Empty')
        
        # Configuration
        self.robot_name = 'diablo'
        self.initial_position = [0.0, 0.0, 0.3]  # x, y, z
        self.initial_orientation = [0.0, 0.0, 0.0, 1.0]  # x, y, z, w (upright)
    
    def reset_callback(self, request, response):
        """Handle reset service call"""
        self.get_logger().info('Reset request received!')
        
        try:
            # Create pose reset request
            pose_request = SetEntityPose.Request()
            pose_request.entity.name = self.robot_name
            pose_request.entity.type = 1  # MODEL type
            
            # Set position
            pose_request.pose.position.x = self.initial_position[0]
            pose_request.pose.position.y = self.initial_position[1]
            pose_request.pose.position.z = self.initial_position[2]
            
            # Set orientation (upright)
            pose_request.pose.orientation.x = self.initial_orientation[0]
            pose_request.pose.orientation.y = self.initial_orientation[1]
            pose_request.pose.orientation.z = self.initial_orientation[2]
            pose_request.pose.orientation.w = self.initial_orientation[3]
            
            # Call Gazebo service
            future = self.gz_reset_client.call_async(pose_request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
            
            if future.result() is not None:
                self.get_logger().info(f'Robot {self.robot_name} reset successfully!')
            else:
                self.get_logger().error('Failed to reset robot pose')
            
        except Exception as e:
            self.get_logger().error(f'Error during reset: {str(e)}')
        
        return response


def main(args=None):
    rclpy.init(args=args)
    node = ResetWorldNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()