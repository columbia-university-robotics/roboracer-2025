import signal

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions


def run_node(node_type: type[Node], args=None) -> None:
    # Interrupting Humble's native message conversion can fail mid-receive.
    # Finish the current callback before tearing down the ROS context.
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        node = node_type()
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        try:
            while not stopping:
                executor.spin_once(timeout_sec=0.25)
        finally:
            executor.shutdown()
            node.destroy_node()
    finally:
        rclpy.try_shutdown()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
