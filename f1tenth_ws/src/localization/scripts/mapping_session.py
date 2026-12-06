#!/usr/bin/env python3
"""Supervise one robot-side mapping session inside its persistent terminal."""

from datetime import datetime
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from nav_msgs.msg import OccupancyGrid
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import Joy, LaserScan
from std_msgs.msg import Float64
from tf2_ros import Buffer, TransformListener


class MappingStatus(Node):
    """Observe actual ROS data and initialize steering feedback if needed."""

    def __init__(self):
        super().__init__('mapping_session')
        self.last_joy = None
        self.last_scan = None
        self.map_received = False
        self.buffer = Buffer()
        self.transforms = TransformListener(self.buffer, self)
        self.calibration = self.create_client(
            GetParameters, '/ackermann_to_vesc_node/get_parameters')
        self.servo = self.create_publisher(Float64, '/commands/servo/position', 10)
        self.calibration_request = None
        self.steering_initialized = False
        self.create_subscription(Joy, '/joy', self.receive_joy, qos_profile_sensor_data)
        self.create_subscription(
            LaserScan, '/scan', self.receive_scan, qos_profile_sensor_data)
        self.create_subscription(
            OccupancyGrid, '/map', self.receive_map,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def receive_joy(self, message):
        self.last_joy = (monotonic(), any(message.buttons))

    def receive_scan(self, message):
        if message.ranges:
            self.last_scan = monotonic()

    def receive_map(self, message):
        self.map_received = bool(message.info.width and message.info.height and message.data)

    def missing_inputs(self):
        missing = []
        now = monotonic()
        if self.last_joy is None or now - self.last_joy[0] > 2:
            missing.append('controller input on /joy')
        if self.last_scan is None or now - self.last_scan > 2:
            missing.append('LiDAR data on /scan')
        if not self.buffer.can_transform('odom', 'base_link', Time(), Duration()):
            missing.append('odom → base_link transform')
        if not self.map_received:
            missing.append('first map on /map')
        return missing

    def initialize_steering(self):
        if self.steering_initialized or not self.servo.get_subscription_count():
            return
        if self.last_joy is None or self.last_joy[1] or monotonic() - self.last_joy[0] > 2:
            return
        if self.calibration_request is None:
            if self.calibration.service_is_ready():
                self.calibration_request = self.calibration.call_async(
                    GetParameters.Request(names=['steering_angle_to_servo_offset']))
            return
        if not self.calibration_request.done():
            return
        self.steering_initialized = True
        values = self.calibration_request.result().values
        if values and values[0].type == ParameterType.PARAMETER_DOUBLE:
            center = values[0].double_value
            if 0.0 < center < 1.0:
                self.servo.publish(Float64(data=center))
                print('Sent the calibrated steering center to initialize odometry.', flush=True)
                return
        print('Steering calibration is unavailable. Check the VESC configuration.', flush=True)


def stop_process(process):
    """Let ROS launch clean up its nodes before escalating."""
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def save_map(receipt):
    maps = Path.home() / 'maps'
    name = datetime.now().strftime('map_%Y%m%d_%H%M%S_%f')
    maps.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.mapping-', dir=maps) as temporary:
        base = Path(temporary) / name
        command = [
            'ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', str(base), '--fmt', 'pgm',
            '--ros-args', '-p', 'save_map_timeout:=10.0',
        ]
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            if process.wait(timeout=20) != 0:
                return False
        except subprocess.TimeoutExpired:
            return False
        finally:
            stop_process(process)
        image = base.with_suffix('.pgm')
        yaml_file = base.with_suffix('.yaml')
        if not (image.is_file() and yaml_file.is_file()):
            return False
        image.rename(maps / image.name)
        yaml_file.rename(maps / yaml_file.name)
    result = f'Saved {maps / image.name} and {maps / yaml_file.name}'
    print(result, flush=True)
    receipt.write_text(result + '\n')
    return True


def run_mapping(node, foxglove, joy_config, log_path):
    # A little discovery time catches a bringup started outside this session.
    deadline = monotonic() + 2
    while monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    owned_nodes = {'vesc_driver_node', 'vesc_to_odom_node', 'urg_node', 'slam_toolbox',
                   'joy', 'joy_node', 'joy_teleop', 'ackermann_mux'}
    if foxglove == 'true':
        owned_nodes.add('foxglove_bridge')
    existing = owned_nodes.intersection(node.get_node_names())
    if existing:
        raise RuntimeError('Stop the existing robot stack first: ' + ', '.join(sorted(existing)))

    launch = ['ros2', 'launch', 'localization', 'mapping_session.launch.py',
              f'foxglove:={foxglove}']
    if joy_config:
        launch.append(f'joy_config:={Path(joy_config).expanduser().resolve(strict=True)}')
    print(f'Robot log: {log_path}', flush=True)
    print('Ctrl+B then D detaches. Re-run the same command to reconnect.', flush=True)
    print(f'Foxglove: {"enabled" if foxglove == "true" else "off"}', flush=True)
    with log_path.open('a') as log:
        process = subprocess.Popen(
            launch, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
        started = monotonic()
        previous = None
        try:
            while process.poll() is None:
                rclpy.spin_once(node, timeout_sec=0.2)
                missing = node.missing_inputs()
                if 'odom → base_link transform' in missing and monotonic() - started > 5:
                    node.initialize_steering()
                if missing != previous:
                    print('Waiting for ' + ', '.join(missing) if missing else
                          'Ready to map. Stop the car before pressing Enter to save and exit.',
                          flush=True)
                    previous = missing
                if select.select([sys.stdin], [], [], 0)[0]:
                    if sys.stdin.readline() == '':
                        raise RuntimeError('The mapping terminal closed.')
                    if not node.map_received:
                        print('Wait for the first map before saving.', flush=True)
                        continue
                    try:
                        if save_map(log_path.parent / 'last-save'):
                            return
                    except OSError as error:
                        print(error, file=sys.stderr, flush=True)
                    print('Save failed. Mapping is still running. Press Enter to retry.',
                          flush=True)
            raise RuntimeError(
                f'Robot launch exited with code {process.returncode}. See {log_path}')
        finally:
            stop_process(process)


def interrupt_session(_signum, _frame):
    raise KeyboardInterrupt


def main():
    foxglove, joy_config = sys.argv[1:]
    state = Path(os.environ.get('XDG_STATE_HOME') or Path.home() / '.local/state')
    log_dir = state / 'roboracer' / 'mapping'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / datetime.now().strftime('%Y%m%d_%H%M%S_%f.log')
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupt_session)
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = MappingStatus()
    try:
        run_mapping(node, foxglove, joy_config, log_path)
    except KeyboardInterrupt:
        print('Mapping stopped.', flush=True)
    except (OSError, RuntimeError) as error:
        print(error, file=sys.stderr, flush=True)
        # Keep the error visible long enough for the attached operator to read it.
        input('Press Enter to close this session. ')
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
