#!/usr/bin/env python3

import json
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs
import rclpy
import torch
from geometry_msgs.msg import PointStamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Empty, String
from std_msgs.msg import Int32
from ultralytics import SAM, YOLO

from apple_interfaces.msg import ApplePosition, ApplePositionArray


class AppleDetectorNode(Node):
    """Detect tracked apples and publish their 3D camera coordinates."""

    def __init__(self):
        super().__init__('apple_detector')

        self.declare_parameter('yolo_model_path', '')
        self.declare_parameter('sam_model_path', '')
        self.declare_parameter('confidence_threshold', 0.9)
        self.declare_parameter('enable_sam', False)
        self.declare_parameter('sam_every_n_frames', 3)
        # The PyQt GUI subscribes to the annotated image topic.  Keep OpenCV's
        # separate desktop window disabled unless explicitly requested.
        self.declare_parameter('show_image', False)
        self.declare_parameter('publish_topic', '/apple_positions')
        self.declare_parameter('publish_target_point', True)
        self.declare_parameter('target_point_topic', '/apple/target_point')
        self.declare_parameter(
            'annotated_image_topic', '/apple/annotated_image')
        self.declare_parameter('target_info_topic', '/apple/target_info')
        self.declare_parameter('target_apple_id', -1)
        self.declare_parameter(
            'camera_frame', 'camera_color_optical_frame')
        self.declare_parameter('camera_serial', '')
        self.declare_parameter('timer_period', 0.01)
        self.declare_parameter('depth_window_radius', 3)
        self.declare_parameter('apple_radius_m', 0.03)
        self.declare_parameter('target_stability_frames', 5)
        self.declare_parameter('target_max_jitter_m', 0.015)
        self.declare_parameter('target_min_distance_m', 0.15)
        self.declare_parameter('target_max_distance_m', 1.20)

        yolo_path = self.get_parameter(
            'yolo_model_path').get_parameter_value().string_value
        sam_path = self.get_parameter(
            'sam_model_path').get_parameter_value().string_value
        self.confidence = self.get_parameter(
            'confidence_threshold').get_parameter_value().double_value
        self.add_on_set_parameters_callback(self._on_parameters_set)
        self.enable_sam = self.get_parameter(
            'enable_sam').get_parameter_value().bool_value
        self.sam_every_n_frames = max(
            1,
            self.get_parameter(
                'sam_every_n_frames').get_parameter_value().integer_value)
        self.show_image = self.get_parameter(
            'show_image').get_parameter_value().bool_value
        publish_topic = self.get_parameter(
            'publish_topic').get_parameter_value().string_value
        self.publish_target_point = self.get_parameter(
            'publish_target_point').get_parameter_value().bool_value
        target_point_topic = self.get_parameter(
            'target_point_topic').get_parameter_value().string_value
        annotated_image_topic = self.get_parameter(
            'annotated_image_topic').get_parameter_value().string_value
        target_info_topic = self.get_parameter(
            'target_info_topic').get_parameter_value().string_value
        self.target_apple_id = self.get_parameter(
            'target_apple_id').get_parameter_value().integer_value
        self.camera_frame = self.get_parameter(
            'camera_frame').get_parameter_value().string_value
        camera_serial = self.get_parameter(
            'camera_serial').get_parameter_value().string_value.strip()
        timer_period = self.get_parameter(
            'timer_period').get_parameter_value().double_value
        self.depth_window_radius = max(
            0,
            self.get_parameter(
                'depth_window_radius').get_parameter_value().integer_value)
        self.apple_radius_m = max(
            0.0,
            self.get_parameter(
                'apple_radius_m').get_parameter_value().double_value)
        self.target_stability_frames = max(
            1,
            self.get_parameter(
                'target_stability_frames').get_parameter_value().integer_value)
        self.target_max_jitter_m = max(
            0.0,
            self.get_parameter(
                'target_max_jitter_m').get_parameter_value().double_value)
        self.target_min_distance_m = max(
            0.0,
            self.get_parameter(
                'target_min_distance_m').get_parameter_value().double_value)
        self.target_max_distance_m = max(
            self.target_min_distance_m,
            self.get_parameter(
                'target_max_distance_m').get_parameter_value().double_value)

        if not yolo_path:
            raise RuntimeError(
                'Parameter "yolo_model_path" must point to the YOLO weights.')
        if not os.path.isfile(yolo_path):
            raise FileNotFoundError(
                'YOLO model was not found: {0}'.format(yolo_path))
        if self.enable_sam and not sam_path:
            raise RuntimeError(
                'Parameter "sam_model_path" is required when enable_sam=true.')
        if self.enable_sam and not os.path.isfile(sam_path):
            raise FileNotFoundError(
                'SAM model was not found: {0}'.format(sam_path))

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.get_logger().info(
            'Loading YOLO model on {0}: {1}'.format(
                self.device, yolo_path))
        self.yolo_model = YOLO(yolo_path)
        self.sam_model = SAM(sam_path) if self.enable_sam else None

        self.publisher = self.create_publisher(
            ApplePositionArray, publish_topic, 10)
        self.target_point_publisher = self.create_publisher(
            PointStamped, target_point_topic, 10)
        self.annotated_image_publisher = self.create_publisher(
            CompressedImage, annotated_image_topic, 2)
        self.target_info_publisher = self.create_publisher(
            String, target_info_topic, 10)
        self.create_subscription(Int32, '/apple/select_target_id', self._select_target_cb, 10)
        self.create_subscription(Empty, '/apple/reset_ids', self._reset_ids_cb, 10)

        self.pipeline = rs.pipeline()
        config = rs.config()
        if camera_serial:
            config.enable_device(camera_serial)
        config.enable_stream(
            rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(
            rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.align = rs.align(rs.stream.color)
        self.pipeline_started = False
        pipeline_profile = self.pipeline.start(config)
        self.pipeline_started = True
        camera_device = pipeline_profile.get_device()
        camera_name = camera_device.get_info(rs.camera_info.name)
        selected_serial = camera_device.get_info(rs.camera_info.serial_number)
        firmware = camera_device.get_info(rs.camera_info.firmware_version)
        self.get_logger().info(
            'RealSense started: {0}, serial={1}, firmware={2}'.format(
                camera_name, selected_serial, firmware))

        self.frame_count = 0
        self.last_masks_by_id = {}
        self.target_history_id = None
        self.target_history = []
        self.confidence_by_id = {}
        self.display_id_by_track = {}
        self.last_process_started = None
        self.timer = self.create_timer(timer_period, self.process_frame)

        if self.show_image:
            cv2.namedWindow('Apple detector', cv2.WINDOW_NORMAL)

        self.get_logger().info(
            'Apple detector started; publishing on {0}'.format(
                publish_topic))
        if self.publish_target_point:
            self.get_logger().info(
                'Publishing picker target point on {0}'.format(
                    target_point_topic))

    def _on_parameters_set(self, parameters):
        for parameter in parameters:
            if parameter.name != 'confidence_threshold':
                continue
            try:
                confidence = float(parameter.value)
            except (TypeError, ValueError):
                return SetParametersResult(
                    successful=False,
                    reason='confidence_threshold must be a number')
            if not 0.0 <= confidence <= 1.0:
                return SetParametersResult(
                    successful=False,
                    reason='confidence_threshold must be in [0, 1]')
            self.confidence = confidence
        return SetParametersResult(successful=True)

    def process_frame(self):
        self.last_process_started = time.monotonic()

        frames = self.pipeline.poll_for_frames()
        if not frames:
            return

        aligned_frames = self.align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        if not depth_frame or not color_frame:
            return

        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())
        color_intrinsics = (
            color_frame.profile.as_video_stream_profile().intrinsics)

        results = self.yolo_model.track(
            color_image,
            conf=self.confidence,
            device=self.device,
            persist=True,
            tracker='bytetrack.yaml',
            verbose=False)

        detections = self._extract_detections(results)
        self._assign_display_ids(detections)
        masks = self._get_masks(color_image, detections)
        message = ApplePositionArray()

        # The requirement asks for the current time. This is the ROS time at
        # which this frame's detection result is assembled for publication.
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.camera_frame

        display_image = color_image.copy()
        current_confidence_by_id = {}

        for detection in detections:
            track_id = detection['id']
            if track_id < 0:
                continue
            display_id = detection['display_id']

            x1, y1, x2, y2 = detection['box']
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            depth = self._get_depth(
                depth_frame,
                depth_image,
                center_x,
                center_y,
                masks.get(track_id))
            if depth <= 0.0:
                continue

            point = rs.rs2_deproject_pixel_to_point(
                color_intrinsics, [center_x, center_y], depth)

            apple = ApplePosition()
            apple.id = int(display_id)
            apple.confidence = float(detection['confidence'])
            apple.x = float(point[0])
            apple.y = float(point[1])
            apple.z = float(point[2])
            message.apples.append(apple)
            current_confidence_by_id[display_id] = float(
                detection['confidence'])

            self._draw_detection(
                display_image, detection, apple, center_x, center_y)

        self.confidence_by_id = current_confidence_by_id

        # An empty array is also published. The receiver can then distinguish
        # "no apples in this frame" from "the detector stopped publishing".
        self.publisher.publish(message)
        self._publish_target_point(message)
        self._publish_annotated_image(display_image, message.header)

        if self.show_image:
            cv2.imshow('Apple detector', display_image)
            cv2.waitKey(1)

        self.frame_count += 1

    @staticmethod
    def _extract_detections(results):
        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = [
                    int(value) for value in box.xyxy[0].tolist()]
                track_id = (
                    int(box.id[0].item()) if box.id is not None else -1)
                detections.append({
                    'id': track_id,
                    'confidence': float(box.conf[0].item()),
                    'box': [x1, y1, x2, y2],
                })
        return detections

    def _assign_display_ids(self, detections):
        active_tracks = {d['id'] for d in detections if d['id'] >= 0}
        self.display_id_by_track = {
            track: display for track, display in self.display_id_by_track.items()
            if track in active_tracks
        }
        used = set(self.display_id_by_track.values())
        for detection in detections:
            track = detection['id']
            if track < 0:
                continue
            if track not in self.display_id_by_track:
                display = 1
                while display in used:
                    display += 1
                self.display_id_by_track[track] = display
                used.add(display)
            detection['display_id'] = self.display_id_by_track[track]

    def _reset_ids_cb(self, _message):
        self.display_id_by_track.clear()
        self.last_masks_by_id.clear()
        self._reset_target_history()
        self.get_logger().info('Apple display IDs reset')

    def _get_masks(self, color_image, detections):
        if not self.enable_sam or not detections:
            return {}

        if self.frame_count % self.sam_every_n_frames != 0:
            return {
                detection['id']: self.last_masks_by_id[detection['id']]
                for detection in detections
                if detection['id'] in self.last_masks_by_id
            }

        boxes = [detection['box'] for detection in detections]
        results = self.sam_model(
            color_image,
            bboxes=boxes,
            device=self.device,
            verbose=False)
        if not results or results[0].masks is None:
            return {}

        masks = {}
        mask_data = results[0].masks.data.cpu().numpy()
        for detection, raw_mask in zip(detections, mask_data):
            track_id = detection['id']
            if track_id < 0:
                continue
            mask = cv2.resize(
                raw_mask.astype(np.uint8),
                (color_image.shape[1], color_image.shape[0]),
                interpolation=cv2.INTER_NEAREST).astype(bool)
            masks[track_id] = mask
            self.last_masks_by_id[track_id] = mask
        return masks

    def _get_depth(
            self, depth_frame, depth_image, center_x, center_y, mask):
        if mask is not None:
            values = depth_image[mask]
            values = values[values > 0]
            if values.size:
                return float(np.median(values) * depth_frame.get_units())

        radius = self.depth_window_radius
        height, width = depth_image.shape
        x1 = max(0, center_x - radius)
        x2 = min(width, center_x + radius + 1)
        y1 = max(0, center_y - radius)
        y2 = min(height, center_y + radius + 1)
        values = depth_image[y1:y2, x1:x2]
        values = values[values > 0]
        if values.size:
            return float(np.median(values) * depth_frame.get_units())
        return float(depth_frame.get_distance(center_x, center_y))

    @staticmethod
    def _draw_detection(image, detection, apple, center_x, center_y):
        x1, y1, x2, y2 = detection['box']
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = (
            'ID {0} {1:.2f} X:{2:.3f} Y:{3:.3f} Z:{4:.3f}m'.format(
                apple.id,
                detection['confidence'],
                apple.x,
                apple.y,
                apple.z))
        cv2.putText(
            image,
            text,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2)
        cv2.circle(image, (center_x, center_y), 4, (255, 0, 0), -1)

    def _publish_annotated_image(self, image, header):
        success, encoded = cv2.imencode(
            '.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not success:
            self.get_logger().warning('Failed to encode annotated camera frame')
            return
        message = CompressedImage()
        message.header = header
        message.format = 'jpeg'
        message.data = encoded.tobytes()
        self.annotated_image_publisher.publish(message)



    def _publish_target_point(self, message):

        if not self.publish_target_point or not message.apples:
            self._reset_target_history()
            return



        target = self._select_target_apple(message.apples)

        if target is None:
            self._reset_target_history()
            return

        surface = np.array([target.x, target.y, target.z], dtype=np.float64)
        distance = float(np.linalg.norm(surface))
        if (
                not np.isfinite(distance)
                or distance < self.target_min_distance_m
                or distance > self.target_max_distance_m):
            self._reset_target_history()
            return

        # RealSense measures the visible apple surface.  Approximate the fruit
        # as a sphere and move one radius farther along the camera ray so the
        # published target represents the sphere center.
        center = surface * ((distance + self.apple_radius_m) / distance)

        if self.target_history_id != target.id:
            self.target_history_id = target.id
            self.target_history = []
        self.target_history.append(center)
        self.target_history = self.target_history[-self.target_stability_frames:]
        if len(self.target_history) < self.target_stability_frames:
            return

        samples = np.stack(self.target_history)
        stable_center = samples.mean(axis=0)
        jitter = np.linalg.norm(samples - stable_center, axis=1)
        if self.target_max_jitter_m > 0.0 and float(jitter.max()) > self.target_max_jitter_m:
            return

        point = PointStamped()
        point.header = message.header
        point.point.x = float(stable_center[0])
        point.point.y = float(stable_center[1])
        point.point.z = float(stable_center[2])
        self.target_point_publisher.publish(point)

        target_info = {
            'id': int(target.id),
            'confidence': float(
                self.confidence_by_id.get(target.id, 0.0)),
            'camera_xyz_m': [float(value) for value in stable_center],
        }
        self.target_info_publisher.publish(
            String(data=json.dumps(target_info, separators=(',', ':'))))

    def _reset_target_history(self):
        self.target_history_id = None
        self.target_history = []



    def _select_target_apple(self, apples):

        if self.target_apple_id >= 0:

            for apple in apples:

                if apple.id == self.target_apple_id:

                    return apple

            return None



        # -1 means that the operator has not confirmed a target.  Never fall
        # back to an automatic nearest/highest-confidence choice.
        return None

    def _select_target_cb(self, message):
        self.target_apple_id = int(message.data)
        self._reset_target_history()
        self.get_logger().info('Selected apple ID set to {}'.format(self.target_apple_id))



    def destroy_node(self):
        if getattr(self, 'pipeline_started', False):
            self.pipeline.stop()
            self.pipeline_started = False
        if getattr(self, 'show_image', False):
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = AppleDetectorNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        if node is not None:
            node.get_logger().fatal(str(exc))
        else:
            print('Failed to start apple_detector: {0}'.format(exc))
        raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
