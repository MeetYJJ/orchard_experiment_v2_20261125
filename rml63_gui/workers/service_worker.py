import time

import rclpy
from rcl_interfaces.srv import SetParameters
from PyQt5.QtCore import QThread, pyqtSignal
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from std_srvs.srv import Trigger


class TriggerServiceWorker(QThread):
    completed = pyqtSignal(bool, str)

    def __init__(self, service_name, timeout_sec=120.0, parent=None):
        super().__init__(parent)
        self.service_name = str(service_name)
        self.timeout_sec = float(timeout_sec)
        self._cancel_requested = False

    def run(self):
        node = None
        executor = None
        try:
            suffix = self.service_name.strip("/").replace("/", "_")
            node = rclpy.create_node(
                "rml63_gui_{}_{:x}".format(suffix, id(self))
            )
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            client = node.create_client(Trigger, self.service_name)
            deadline = time.monotonic() + min(10.0, self.timeout_sec)
            while (
                rclpy.ok()
                and not self._cancel_requested
                and not client.wait_for_service(timeout_sec=0.2)
            ):
                if time.monotonic() >= deadline:
                    self.completed.emit(
                        False,
                        "服务不可用：{}".format(self.service_name),
                    )
                    return
            if self._cancel_requested or not rclpy.ok():
                self.completed.emit(False, "请求已取消")
                return

            future = client.call_async(Trigger.Request())
            deadline = time.monotonic() + self.timeout_sec
            while (
                rclpy.ok()
                and not self._cancel_requested
                and not future.done()
                and time.monotonic() < deadline
            ):
                executor.spin_once(timeout_sec=0.05)
            if self._cancel_requested:
                future.cancel()
                self.completed.emit(False, "请求已取消")
                return
            if not future.done():
                future.cancel()
                self.completed.emit(
                    False, "服务调用超时：{}".format(self.service_name)
                )
                return
            response = future.result()
            if response is None:
                self.completed.emit(False, "服务未返回响应")
                return
            self.completed.emit(bool(response.success), str(response.message))
        except Exception as exc:
            self.completed.emit(False, str(exc))
        finally:
            if executor is not None and node is not None:
                executor.remove_node(node)
                executor.shutdown()
            if node is not None:
                node.destroy_node()

    def cancel(self):
        self._cancel_requested = True


class ParameterServiceWorker(QThread):
    completed = pyqtSignal(bool, str)

    def __init__(self, node_name, values, parent=None):
        super().__init__(parent)
        self.node_name = str(node_name).rstrip("/")
        self.values = dict(values)
        self._cancel_requested = False

    def run(self):
        node = None
        executor = None
        try:
            suffix = self.node_name.strip("/").replace("/", "_")
            node = rclpy.create_node(
                "rml63_gui_parameter_setter_{}_{:x}".format(
                    suffix, id(self)
                )
            )
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            service_name = self.node_name + "/set_parameters"
            client = node.create_client(SetParameters, service_name)
            deadline = time.monotonic() + 5.0
            while (
                rclpy.ok()
                and not self._cancel_requested
                and not client.wait_for_service(timeout_sec=0.2)
            ):
                if time.monotonic() >= deadline:
                    self.completed.emit(False, "参数服务不可用：{}".format(service_name))
                    return
            if self._cancel_requested or not rclpy.ok():
                self.completed.emit(False, "参数更新已取消")
                return

            request = SetParameters.Request()
            request.parameters = [
                Parameter(name=name, value=value).to_parameter_msg()
                for name, value in self.values.items()
            ]
            future = client.call_async(request)
            deadline = time.monotonic() + 5.0
            while (
                rclpy.ok()
                and not self._cancel_requested
                and not future.done()
                and time.monotonic() < deadline
            ):
                executor.spin_once(timeout_sec=0.05)
            if self._cancel_requested:
                future.cancel()
                self.completed.emit(False, "参数更新已取消")
                return
            if not future.done():
                future.cancel()
                self.completed.emit(False, "参数更新超时")
                return
            response = future.result()
            if response is None:
                self.completed.emit(False, "参数服务未返回响应")
                return
            failures = [
                result.reason or "控制节点拒绝参数"
                for result in response.results
                if not result.successful
            ]
            if failures:
                self.completed.emit(False, "；".join(failures))
                return
            self.completed.emit(True, "参数已立即应用")
        except Exception as exc:
            self.completed.emit(False, str(exc))
        finally:
            if executor is not None and node is not None:
                executor.remove_node(node)
                executor.shutdown()
            if node is not None:
                node.destroy_node()

    def cancel(self):
        self._cancel_requested = True
