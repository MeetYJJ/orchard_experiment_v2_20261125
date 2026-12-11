import time

from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QCloseEvent, QFont
from PyQt5.QtWidgets import (
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from rml63_gui.config import (
    ARM_CONFIG,
    AUTO_PICK_SERVICE,
    HOME_SERVICE,
    PICK_SERVICE,
    STOP_SERVICE,
    URDF_PATH,
    VISION_CONFIG,
)
from rml63_gui.ui.camera_widget import CameraWidget
from rml63_gui.ui.parameter_widget import ParameterWidget
from rml63_gui.utils.gui_logger import format_log_html
from rml63_gui.visualization.robot_viewer import RobotViewer
from rml63_gui.workers.cleanup_worker import (
    ProcessCleanupWorker,
    project_processes_running,
    terminate_project_processes,
)
from rml63_gui.workers.process_manager import StackProcessManager
from rml63_gui.workers.ros_worker import RosWorker
from rml63_gui.workers.service_worker import (
    ParameterServiceWorker,
    TriggerServiceWorker,
)


TASK_STATE_NAMES = {
    "DISCONNECTED": "未连接机械臂",
    "IDLE": "空闲",
    "OPEN_GRIPPER": "打开夹爪",
    "MOVE_PRE_GRASP": "移动至预抓取点",
    "MOVE_GRASP": "移动至抓取点",
    "CLOSE_GRIPPER": "闭合夹爪",
    "GRIPPER_SETTLE": "等待夹爪闭合完成",
    "GRASPED_HOLDING": "已夹持",
    "TWIST_J6": "旋转第六轴",
    "RETREAT": "回撤",
    "HOME": "返回初始位",
    "RELEASE_GRIPPER": "松开夹爪",
    "ABORT_REQUESTED": "机械臂被急停",
    "DRY_RUN_DONE": "规划检查完成",
    "DONE": "完成",
    "FAILED": "失败",
    "SAFETY_STOP": "安全停止",
}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RML63-B 视觉抓取系统")
        self.resize(1480, 900)
        self.setMinimumSize(1120, 720)

        self.robot_connected = False
        self.camera_connected = False
        self.task_active = False
        self.task_state_value = "IDLE"
        self._emergency_stop_requested = False
        self.latest_target_base = None
        self.latest_target_info = None
        self.latest_joint_deg = None
        self.pending_target_id = None
        self.confirmed_target_id = None
        self.service_workers = []
        self.cleanup_worker = None
        self._closing = False
        self._exit_requested = False
        self._last_repeated_log = {}

        self.process_manager = StackProcessManager(self)
        self.process_manager.log.connect(self.append_log)
        self.process_manager.process_state.connect(self._process_state_changed)

        self.ros_worker = RosWorker(self)
        self.ros_worker.robot_connection.connect(self._set_robot_connected)
        self.ros_worker.camera_connection.connect(self._set_camera_connected)
        self.ros_worker.robot_state.connect(self._update_robot_state)
        self.ros_worker.task_state.connect(self._set_task_state)
        self.ros_worker.task_active.connect(self._set_task_active)
        self.ros_worker.target_base.connect(self._update_target_base)
        self.ros_worker.target_info.connect(self._update_target_info)
        self.ros_worker.apple_positions.connect(self._update_apple_positions)
        self.ros_worker.camera_frame.connect(self._update_camera_frame)
        self.ros_worker.log.connect(self.append_log)

        self._build_ui()
        self._apply_style()
        self._set_task_state("DISCONNECTED")
        self.ros_worker.start()

        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self._refresh_controls)
        self.refresh_timer.start(500)
        self.append_log("INFO", "界面已启动，请连接相机和机械臂")

    def _build_ui(self):
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(7)
        root_layout.addWidget(self._build_top_bar())

        vertical_splitter = QSplitter(Qt.Vertical)
        horizontal_splitter = QSplitter(Qt.Horizontal)
        horizontal_splitter.addWidget(self._build_left_panel())
        horizontal_splitter.addWidget(self._build_main_tabs())
        horizontal_splitter.setSizes([350, 1050])

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setAcceptRichText(True)
        log_group = QGroupBox("系统日志")
        log_layout = QVBoxLayout(log_group)
        log_layout.setContentsMargins(6, 8, 6, 6)
        log_layout.addWidget(self.log_view)

        vertical_splitter.addWidget(horizontal_splitter)
        vertical_splitter.addWidget(log_group)
        vertical_splitter.setSizes([680, 210])
        root_layout.addWidget(vertical_splitter, 1)
        self.setCentralWidget(root)

    def _build_top_bar(self):
        frame = QFrame()
        frame.setObjectName("topBar")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(12, 7, 12, 7)

        title = QLabel("RML63-B 视觉抓取系统")
        title.setObjectName("titleLabel")
        title.setFont(QFont("Sans Serif", 14, QFont.Bold))
        layout.addWidget(title)
        layout.addSpacing(18)

        self.top_robot = QLabel()
        self.top_camera = QLabel()
        layout.addWidget(self.top_robot)
        layout.addWidget(self.top_camera)
        layout.addStretch(1)

        self.robot_button = QPushButton("连接机械臂")
        self.camera_button = QPushButton("连接相机")
        self.home_button = QPushButton("返回初始位")
        self.stop_button = QPushButton("急停")
        self.exit_button = QPushButton("退出软件")
        self.stop_button.setObjectName("stopButton")
        self.exit_button.setObjectName("exitButton")
        self.robot_button.clicked.connect(self._toggle_robot)
        self.camera_button.clicked.connect(self._toggle_camera)
        self.home_button.clicked.connect(self._move_home)
        self.stop_button.clicked.connect(self._stop_motion)
        self.exit_button.clicked.connect(self._exit_application)
        for button in (
            self.robot_button,
            self.camera_button,
            self.home_button,
            self.stop_button,
            self.exit_button,
        ):
            layout.addWidget(button)

        self._set_indicator(self.top_robot, "机械臂", False)
        self._set_indicator(self.top_camera, "相机", False)
        return frame

    def _build_left_panel(self):
        self.left_tabs = QTabWidget()
        self.left_tabs.setMinimumWidth(320)
        self.left_tabs.addTab(self._build_status_page(), "状态与控制")

        self.parameter_widget = ParameterWidget(ARM_CONFIG, VISION_CONFIG)
        self.parameter_widget.log.connect(self.append_log)
        self.parameter_widget.parameters_saved.connect(
            self._parameters_saved
        )
        self.parameter_widget.current_home_requested.connect(
            self._use_current_pose_as_home
        )
        parameter_scroll = QScrollArea()
        parameter_scroll.setWidgetResizable(True)
        parameter_scroll.setWidget(self.parameter_widget)
        self.left_tabs.addTab(parameter_scroll, "参数设置")
        return self.left_tabs

    def _build_status_page(self):
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)

        robot_group = QGroupBox("机械臂状态")
        robot_form = QFormLayout(robot_group)
        self.connection_value = QLabel("未连接")
        self.motion_value = QLabel("空闲")
        self.tcp_values = [QLabel("--") for _ in range(6)]

        def add_state_row(form, name, value, compact=False):
            name_label = QLabel(name)
            name_label.setAlignment(Qt.AlignCenter)
            name_label.setMinimumWidth(125)
            name_label.setMinimumHeight(22)
            name_label.setObjectName("compactStateField" if compact else "stateField")
            value.setAlignment(Qt.AlignCenter)
            value.setMinimumWidth(100)
            value.setMinimumHeight(22)
            value.setObjectName("compactStateValue" if compact else "stateValue")
            form.addRow(name_label, value)

        add_state_row(robot_form, "连接状态", self.connection_value, True)
        add_state_row(robot_form, "运动状态", self.motion_value, True)
        for name, label in zip(
            ("TCP X（毫米）", "TCP Y（毫米）", "TCP Z（毫米）", "RX（°）", "RY（°）", "RZ（°）"),
            self.tcp_values,
        ):
            add_state_row(robot_form, name, label, True)

        joint_group = QGroupBox("关节状态")
        joint_form = QFormLayout(joint_group)
        self.joint_values = [QLabel("--") for _ in range(6)]
        for index, label in enumerate(self.joint_values):
            add_state_row(joint_form, "J{} (°)".format(index + 1), label, True)

        apple_group = QGroupBox("苹果目标")
        apple_layout = QVBoxLayout(apple_group)
        apple_form = QFormLayout()
        self.apple_id = QLabel("--")
        self.apple_confidence = QLabel("--")
        self.apple_values = [QLabel("--") for _ in range(3)]
        add_state_row(apple_form, "苹果编号", self.apple_id, True)
        add_state_row(apple_form, "置信度", self.apple_confidence, True)
        for name, label in zip(("基座 X（毫米）", "基座 Y（毫米）", "基座 Z（毫米）"), self.apple_values):
            add_state_row(apple_form, name, label, True)

        apple_layout.addLayout(apple_form)
        self.apple_table = QTableWidget(0, 5)
        self.apple_table.setHorizontalHeaderLabels(["ID", "置信度", "X (m)", "Y (m)", "Z (m)"])
        self.apple_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.apple_table.setSelectionMode(QTableWidget.SingleSelection)
        self.apple_table.itemSelectionChanged.connect(self._apple_row_selected)
        apple_layout.addWidget(self.apple_table)
        self.confirm_target_button = QPushButton("确认目标")
        self.confirm_target_button.clicked.connect(self._confirm_target)

        action_group = QGroupBox("抓取任务")
        action_layout = QVBoxLayout(action_group)
        self.task_detail = QLabel("未连接机械臂")
        self.task_detail.setWordWrap(True)
        self.task_detail.setAlignment(Qt.AlignCenter)
        self.task_detail.setMinimumHeight(54)
        self.task_detail.setFont(QFont("Sans Serif", 17, QFont.Bold))
        self.start_button = QPushButton("开始抓取")
        self.start_button.setObjectName("startButton")
        self.start_button.setMinimumHeight(42)
        self.start_button.clicked.connect(self._start_grasp)
        self.auto_pick_button = QPushButton("一键自动抓取")
        self.auto_pick_button.clicked.connect(self._start_auto_pick)
        action_layout.addWidget(self.task_detail)
        action_buttons = QHBoxLayout()
        action_buttons.addWidget(self.confirm_target_button)
        action_buttons.addWidget(self.start_button)
        action_buttons.addWidget(self.auto_pick_button)
        action_layout.addLayout(action_buttons)

        layout.addWidget(action_group)
        layout.addWidget(robot_group)
        layout.addWidget(joint_group)
        layout.addWidget(apple_group)
        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(container)
        return scroll

    def _build_main_tabs(self):
        tabs = QTabWidget()
        self.camera_widget = CameraWidget()
        self.robot_viewer = RobotViewer(URDF_PATH)
        robot_tab = QWidget()
        robot_layout = QVBoxLayout(robot_tab)
        robot_layout.setContentsMargins(6, 6, 6, 6)
        view_controls = QHBoxLayout()
        view_hint = QLabel("RML63-B 机械臂模型    拖动：旋转   滚轮：缩放")
        view_hint.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        view_controls.addWidget(view_hint)
        view_controls.addStretch(1)
        self.reset_view_button = QPushButton("重置视角")
        self.reset_view_button.clicked.connect(self.robot_viewer.reset_view)
        view_controls.addWidget(self.reset_view_button)
        robot_layout.addLayout(view_controls)
        robot_layout.addWidget(self.robot_viewer, 1)
        if self.robot_viewer.load_error:
            QTimer.singleShot(
                0,
                lambda: self.append_log(
                    "ERROR",
                    "URDF 显示失败：{}".format(self.robot_viewer.load_error),
                ),
            )
        else:
            QTimer.singleShot(
                0,
                lambda: self.append_log(
                    "SUCCESS", "RML63-B URDF 已加载"
                ),
            )
        tabs.addTab(self.camera_widget, "相机")
        tabs.addTab(robot_tab, "机械臂三维模型")
        return tabs

    def _apply_style(self):
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background:#f4f6f8; color:#263442; font-size:13px; }
            QFrame#topBar { background:#ffffff; border:1px solid #cfd6dc; }
            QLabel#titleLabel { color:#174f86; }
            QGroupBox { background:#ffffff; border:1px solid #cbd3da; margin-top:10px; padding-top:8px; font-weight:600; }
            QGroupBox::title { subcontrol-origin:margin; left:8px; padding:0 4px; }
            QPushButton { background:#1976d2; color:white; border:0; padding:7px 12px; min-height:20px; }
            QPushButton:hover { background:#1565c0; }
            QPushButton:disabled { background:#aab4bd; }
            QPushButton#startButton { background:#16833b; font-weight:700; }
            QPushButton#startButton:hover { background:#126f32; }
            QPushButton#stopButton { background:#c62828; font-weight:700; }
            QPushButton#stopButton:hover { background:#a91f21; }
            QPushButton#exitButton { background:#4f5963; font-weight:700; }
            QPushButton#exitButton:hover { background:#343b42; }
            QTabWidget::pane { border:1px solid #c8d0d7; background:#ffffff; }
            QTabBar::tab { background:#e3e8ed; padding:8px 16px; }
            QTabBar::tab:selected { background:#1976d2; color:white; }
            QTextEdit, QTableWidget { background:#ffffff; border:1px solid #cbd3da; }
            QLabel#noteLabel { color:#7a4b00; font-size:11px; }
            QLabel#stateField { font-size:14px; }
            QLabel#stateValue { font-size:15px; font-weight:600; }
            QLabel#compactStateField, QLabel#compactStateValue { font-size:13px; }
            """
        )

    @staticmethod
    def _set_indicator(label, name, connected):
        color = "#16833b" if connected else "#c62828"
        state = "已连接" if connected else "未连接"
        label.setText(
            '{}: <span style="color:{};font-size:16px">●</span> {}'.format(
                name, color, state
            )
        )

    def append_log(self, level, message):
        message = str(message).strip()
        if not message or self._closing:
            return
        if "QObject::moveToThread" in message or "Cannot move to target thread" in message:
            return
        if "Locked apple target" in message:
            now = time.monotonic()
            if now - self._last_repeated_log.get("target", 0.0) < 1.0:
                return
            self._last_repeated_log["target"] = now
        self.log_view.append(format_log_html(level, message))
        scrollbar = self.log_view.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _set_robot_connected(self, connected):
        previous = self.robot_connected
        self.robot_connected = bool(connected)
        self._set_indicator(self.top_robot, "机械臂", self.robot_connected)
        self.connection_value.setText(
            "已连接" if self.robot_connected else "未连接"
        )
        self.connection_value.setStyleSheet(
            "color:{};font-weight:600".format(
                "#16833b" if self.robot_connected else "#c62828"
            )
        )
        if previous != self.robot_connected:
            self.append_log(
                "SUCCESS" if self.robot_connected else "WARNING",
                "机械臂已连接" if self.robot_connected else "机械臂连接中断",
            )
        if self.robot_connected:
            if self.task_state_value == "DISCONNECTED":
                self._set_task_state("IDLE")
        else:
            self._emergency_stop_requested = False
            self._set_task_state("DISCONNECTED")
        self._refresh_controls()

    def _set_camera_connected(self, connected):
        previous = self.camera_connected
        self.camera_connected = bool(connected)
        self._set_indicator(self.top_camera, "相机", self.camera_connected)
        if previous != self.camera_connected:
            self.append_log(
                "SUCCESS" if self.camera_connected else "WARNING",
                "相机已连接" if self.camera_connected else "相机连接中断",
            )
        self._refresh_controls()

    def _update_robot_state(self, state):
        joints = state.get("joint_deg", [])
        if len(joints) == 6:
            self.latest_joint_deg = [float(value) for value in joints]
            for label, value in zip(self.joint_values, joints):
                label.setText("{:.3f}".format(value))
            self.robot_viewer.set_joint_degrees(joints)
        pose_values = state.get("position_mm", []) + state.get("rpy_deg", [])
        if len(pose_values) == 6:
            for label, value in zip(self.tcp_values, pose_values):
                label.setText("{:.2f}".format(value))
    def _set_task_state(self, state):
        state = str(state)
        if not self.robot_connected and state != "DISCONNECTED":
            state = "DISCONNECTED"
        if state == "FAILED" and self._emergency_stop_requested:
            state = "ABORT_REQUESTED"
        if state in ("IDLE", "OPEN_GRIPPER", "MOVE_PRE_GRASP"):
            self._emergency_stop_requested = False
        self.task_state_value = state
        display = TASK_STATE_NAMES.get(
            self.task_state_value,
            self.task_state_value.replace("_", " "),
        )
        self.task_detail.setText(display)
        if self.task_state_value == "DONE":
            color, background = "#126f32", "#e4f4e8"
        elif self.task_state_value == "FAILED":
            color, background = "#a91f21", "#fbe8e8"
        elif self.task_state_value in ("ABORT_REQUESTED", "SAFETY_STOP"):
            color, background = "#a85a00", "#fff0db"
        elif self.task_state_value in ("IDLE", "DISCONNECTED"):
            color, background = "#44515d", "#edf1f4"
        else:
            color, background = "#174f86", "#e5f0fa"
        self.task_detail.setStyleSheet(
            "color:{};background:{};border:1px solid {};padding:8px;"
            "font-size:20px;font-weight:700;".format(
                color, background, color
            )
        )
        if self.task_state_value == "DONE":
            self.append_log("SUCCESS", "抓取流程已完成")
        elif self.task_state_value == "FAILED":
            self.append_log("ERROR", "抓取流程失败")

    def _set_task_active(self, active):
        self.task_active = bool(active)
        self.motion_value.setText("运动中" if self.task_active else "空闲")
        self._refresh_controls()

    def _update_target_base(self, target):
        self.latest_target_base = target
        for label, key in zip(self.apple_values, ("x_mm", "y_mm", "z_mm")):
            label.setText("{:.1f}".format(target[key]))
        self._refresh_controls()

    def _update_target_info(self, target):
        self.latest_target_info = target
        self.apple_id.setText(str(target.get("id", "--")))
        self.apple_confidence.setText(
            "{:.3f}".format(float(target.get("confidence", 0.0)))
        )

    def _update_apple_positions(self, apples):
        selected_id = self.pending_target_id
        self.apple_table.blockSignals(True)
        self.apple_table.setUpdatesEnabled(False)
        try:
            self.apple_table.clearContents()
            self.apple_table.setRowCount(len(apples))
            selected_row = -1
            for row, apple in enumerate(apples):
                values = [apple["id"], apple["confidence"], apple["x"], apple["y"], apple["z"]]
                for column, value in enumerate(values):
                    text = str(value) if column == 0 else "{:.3f}".format(float(value))
                    self.apple_table.setItem(row, column, QTableWidgetItem(text))
                if selected_id is not None and int(apple["id"]) == selected_id:
                    selected_row = row
            if selected_row >= 0:
                self.apple_table.selectRow(selected_row)
        except (KeyError, TypeError, ValueError) as exc:
            self.append_log("ERROR", "苹果列表更新失败：{}".format(exc))
        finally:
            self.apple_table.setUpdatesEnabled(True)
            self.apple_table.blockSignals(False)
        self.confirm_target_button.setEnabled(
            selected_id is not None and not self.task_active
        )

    def _apple_row_selected(self):
        row = self.apple_table.currentRow()
        item = self.apple_table.item(row, 0) if row >= 0 else None
        self.pending_target_id = None if item is None else int(item.text())
        self.confirm_target_button.setEnabled(self.pending_target_id is not None and not self.task_active)

    def _confirm_target(self):
        if self.pending_target_id is None or self.task_active:
            return
        self.confirmed_target_id = self.pending_target_id
        if not self.ros_worker.select_target_id(self.confirmed_target_id):
            self.confirmed_target_id = None
            return
        self.append_log("INFO", "已确认苹果目标 ID={}".format(self.confirmed_target_id))
        self._refresh_controls()

    def _update_camera_frame(self, image):
        self.camera_widget.set_image(image)

    def _target_is_fresh(self):
        if not self.latest_target_base:
            return False
        return time.monotonic() - self.latest_target_base.get("received", 0.0) < 2.0

    def _refresh_controls(self):
        robot_running = self.process_manager.is_running("robot")
        camera_running = self.process_manager.is_running("camera")
        cleanup_busy = (
            self.cleanup_worker is not None and self.cleanup_worker.isRunning()
        )
        if cleanup_busy:
            self.robot_button.setText("正在清理进程…")
            self.robot_button.setStyleSheet(
                "QPushButton { background:#d47b00; color:white; }"
            )
            self.camera_button.setText("正在清理进程…")
            self.camera_button.setStyleSheet(
                "QPushButton { background:#d47b00; color:white; }"
            )
        else:
            self._set_connect_button(
                self.robot_button,
                robot_running or self.robot_connected,
                "连接机械臂",
                "断开机械臂",
            )
            self._set_connect_button(
                self.camera_button,
                camera_running or self.camera_connected,
                "连接相机",
                "断开相机",
            )
        self.robot_button.setEnabled(not cleanup_busy)
        self.camera_button.setEnabled(not cleanup_busy)
        self.start_button.setEnabled(
            self.robot_connected
            and self.camera_connected
            and self._target_is_fresh()
            and not self.task_active
            and self.confirmed_target_id is not None
        )
        self.auto_pick_button.setEnabled(
            self.robot_connected
            and self.camera_connected
            and not self.task_active
        )
        self.home_button.setEnabled(self.robot_connected and not self.task_active)
        # Keep software stop available even if the heartbeat is temporarily
        # stale; the service call itself will report if the driver is absent.
        self.stop_button.setEnabled(True)

    @staticmethod
    def _set_connect_button(button, running, connect_text, disconnect_text):
        button.setText(disconnect_text if running else connect_text)
        if running:
            button.setStyleSheet(
                "QPushButton { background:#c62828; color:white; }"
                "QPushButton:hover { background:#a91f21; }"
            )
        else:
            button.setStyleSheet("")

    def _toggle_robot(self):
        if self.process_manager.is_running("robot"):
            if self.task_active:
                QMessageBox.warning(
                    self, "机械臂忙碌", "请先停止当前任务，再断开机械臂。"
                )
                return
            self.process_manager.stop("robot")
        elif self.robot_connected:
            self._start_process_cleanup(
                ("robot",), None, "正在断开外部机械臂进程"
            )
        else:
            # Network/IP configuration is intentionally manual.  The existing
            # launch script only checks connectivity before starting ROS nodes.
            self.process_manager.start_robot()
        self._refresh_controls()

    def _toggle_camera(self):
        if self.process_manager.is_running("camera"):
            self.process_manager.stop("camera")
        elif self.camera_connected:
            self._start_process_cleanup(
                ("camera",), None, "正在断开相机程序"
            )
        else:
            self.process_manager.start_camera()
        self._refresh_controls()

    def _start_process_cleanup(self, kinds, start_after, message):
        if self.cleanup_worker is not None and self.cleanup_worker.isRunning():
            return
        self.append_log("INFO", message)
        worker = ProcessCleanupWorker(kinds, self)
        self.cleanup_worker = worker
        worker.completed.connect(
            lambda success, detail, current=worker, action=start_after: self._cleanup_completed(
                current, action, success, detail
            )
        )
        worker.finished.connect(
            lambda current=worker: self._cleanup_worker_finished(current)
        )
        worker.start()

    def _cleanup_completed(self, worker, start_after, success, message):
        if worker is not self.cleanup_worker:
            return
        self.append_log("SUCCESS" if success else "ERROR", message)
        if success and not self._closing and start_after == "camera":
            self.process_manager.start_camera()
        self._refresh_controls()

    def _cleanup_worker_finished(self, worker):
        if worker is self.cleanup_worker:
            self.cleanup_worker = None
        worker.deleteLater()
        self._refresh_controls()

    def _start_grasp(self):
        if not self.start_button.isEnabled():
            return
        self._emergency_stop_requested = False
        self.append_log("GRASP", "开始执行已验证的抓取流程")
        self._run_service(PICK_SERVICE, 150.0, "抓取")

    def _start_auto_pick(self):
        if not self.auto_pick_button.isEnabled():
            return
        self._emergency_stop_requested = False
        self.append_log("AUTO", "开始按 ID 从小到大自动抓取")
        self._run_service(AUTO_PICK_SERVICE, 5.0, "一键自动抓取")

    def _move_home(self):
        if not self.robot_connected or self.task_active:
            return
        self._emergency_stop_requested = False
        self.append_log("ROBOT", "正在移动至配置的初始位姿")
        self._run_service(HOME_SERVICE, 90.0, "返回初始位")

    def _stop_motion(self):
        self._emergency_stop_requested = True
        self._set_task_state("ABORT_REQUESTED")
        self.append_log("WARNING", "正在向控制器发送急停指令")
        self._run_service(STOP_SERVICE, 3.0, "急停")

    def _exit_application(self):
        self._exit_requested = True
        self.close()

    def _run_service(self, service_name, timeout, purpose):
        worker = TriggerServiceWorker(service_name, timeout, self)
        self.service_workers.append(worker)
        worker.completed.connect(
            lambda success, message, current=worker, task=purpose: self._service_completed(
                current, task, success, message
            )
        )
        worker.finished.connect(
            lambda current=worker: self._service_worker_finished(current)
        )
        worker.start()

    def _service_completed(self, worker, purpose, success, message):
        level = "SUCCESS" if success else "ERROR"
        self.append_log(level, "{}: {}".format(purpose, message))
        self._refresh_controls()

    def _process_state_changed(self, _name, _running):
        self._refresh_controls()

    def _parameters_saved(self, values):
        if self.camera_connected:
            self._run_parameter_update(
                "/apple_detector",
                {"confidence_threshold": values["confidence_threshold"]},
                "苹果检测参数",
            )
        else:
            self.append_log("INFO", "视觉参数将在下次连接相机时生效")

        if self.task_active:
            self.append_log(
                "WARNING", "参数已写入配置文件；任务运行期间不允许应用运动参数"
            )
            return
        if not self.robot_connected:
            self.append_log(
                "INFO", "参数已保存，将在下次连接机械臂时生效"
            )
            return

        picker_values = {
            key: values[key]
            for key in (
                "movej_p_speed",
                "movel_speed",
                "home_speed",
                "home_joint_deg",
                "gripper_tcp_xyz_m",
                "gripper_tcp_rpy_deg",
            )
        }
        self._run_parameter_update(
            "/pick_task_manager", picker_values, "抓取/初始位姿/工具中心点参数"
        )
        tcp_values = {
            "gripper_tcp_xyz_m": values["gripper_tcp_xyz_m"],
            "gripper_tcp_rpy_deg": values["gripper_tcp_rpy_deg"],
        }
        self._run_parameter_update(
            "/gripper_tcp_static_tf_publisher",
            tcp_values,
            "工具中心点配置",
        )
        calibration_values = {
            "rotation_matrix": values["rotation_matrix"],
            "translation_m": values["translation_m"],
        }
        self._run_parameter_update(
            "/hand_eye_static_tf_publisher",
            calibration_values,
            "手眼标定坐标变换",
        )

    def _use_current_pose_as_home(self):
        if not self.robot_connected or self.latest_joint_deg is None:
            self.append_log("WARNING", "无法获取机械臂当前位姿")
            return
        try:
            self.parameter_widget.set_home_joint_deg(self.latest_joint_deg)
            self.append_log("SUCCESS", "当前位姿已同步至初始位姿")
        except Exception as exc:
            self.append_log("ERROR", "同步当前位姿失败：{}".format(exc))

    def _run_parameter_update(self, node_name, values, label):
        worker = ParameterServiceWorker(node_name, values, self)
        self.service_workers.append(worker)
        worker.completed.connect(
            lambda success, message, current=worker, name=label: self._parameter_update_completed(
                current, name, success, message
            )
        )
        worker.finished.connect(
            lambda current=worker: self._service_worker_finished(current)
        )
        worker.start()

    def _parameter_update_completed(self, worker, label, success, message):
        self.append_log(
            "SUCCESS" if success else "ERROR",
            "{}: {}".format(label, message),
        )
    def _service_worker_finished(self, worker):
        if worker in self.service_workers:
            self.service_workers.remove(worker)
        worker.deleteLater()

    def closeEvent(self, event: QCloseEvent):
        if not self._exit_requested and not event.spontaneous():
            event.ignore()
            return
        self._closing = True
        self.refresh_timer.stop()
        if self.cleanup_worker is not None:
            self.cleanup_worker.cancel()
            self.cleanup_worker.wait(5000)
            self.cleanup_worker = None
        robot_process_present = (
            self.robot_connected
            or self.task_active
            or self.process_manager.is_running("robot")
            or project_processes_running(("robot",))
        )
        if robot_process_present:
            # Do not rely only on a possibly stale GUI heartbeat.  Process
            # detection also covers stacks started from another terminal.
            stop_worker = TriggerServiceWorker(STOP_SERVICE, 1.0)
            stop_worker.start()
            if not stop_worker.wait(5000):
                stop_worker.cancel()
                stop_worker.wait(2500)
        for worker in list(self.service_workers):
            worker.cancel()
            worker.wait(7000)
        self.service_workers.clear()
        self.process_manager.stop_all()
        # Also remove matching nodes that were started from another terminal or
        # survived an earlier abnormal GUI exit.
        terminate_project_processes(("camera", "robot"))
        self.ros_worker.stop()
        self.ros_worker.wait(3000)
        event.accept()
