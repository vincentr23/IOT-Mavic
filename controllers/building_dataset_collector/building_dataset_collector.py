"""Webots Mavic controller that flies and creates a YOLO building dataset."""

import math
import os
import sys

from controller import Robot

try:
    import numpy as np
except ImportError:
    sys.exit("The 'numpy' module is required by this controller.")

try:
    import cv2
except ImportError:
    sys.exit("OpenCV is required. Install it with: python -m pip install opencv-python")


def clamp(value, value_min, value_max):
    return min(max(value, value_min), value_max)


def normalize_angle(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def minimum_valid_range(values, minimum, maximum):
    valid = [
        value
        for value in values
        if math.isfinite(value) and minimum <= value <= maximum
    ]
    return min(valid) if valid else float("inf")

class FlightState:
    TAKEOFF = "TAKEOFF"
    FOLLOW_WALL = "FOLLOW_WALL"
    TURN_LEFT = "TURN_LEFT"
    CORNER_ADVANCE = "CORNER_ADVANCE"
    SEARCH_RIGHT = "SEARCH_RIGHT"
    RETURN_HOME = "RETURN_HOME"
    HOVER = "HOVER"


class Mavic(Robot):
    # Original Mavic stabilization gains. The world should use an 8 ms
    # basicTimeStep and default linear/angular damping of 0.5.
    K_VERTICAL_THRUST = 68.5
    K_VERTICAL_OFFSET = 0.6
    K_VERTICAL_P = 3.0
    K_ROLL_P = 50.0
    K_PITCH_P = 30.0

    MAX_YAW_DISTURBANCE = 0.2

    # Inspection configuration.
    TARGET_ALTITUDE = 2.0
    TARGET_WALL_DISTANCE = 2.0
    WALL_DISTANCE_DEADBAND = 0.15
    WALL_YAW_GAIN = 0.1
    WALL_FORWARD_COMMAND = -0.28
    WALL_ANGLE_GAIN = 0.25
    WALL_DISTANCE_GAIN = 0.025
    WALL_ANGLE_DEADBAND = math.radians(4.0)
    MAX_WALL_YAW = 0.12

    # AI configuration.
    AI_CONFIDENCE_THRESHOLD = 0.50
    AI_UPDATE_INTERVAL = 0.20

    # Dataset collection configuration.
    CAPTURE_INTERVAL_SECONDS = 0.50
    VALIDATION_EVERY_N_SAMPLES = 5  # 80/20 train/validation split
    MIN_POLYGON_AREA_PIXELS = 100.0
    SAVE_MASK_PREVIEWS = True
    ENABLE_AI_DURING_COLLECTION = False

    # Obstacle and corner configuration.
    FRONT_WARNING_DISTANCE = 2.5
    FRONT_CRITICAL_DISTANCE = 1.5
    WALL_LOST_DISTANCE = 4.5
    CORNER_ADVANCE_DISTANCE = 1.5
    SEARCH_TIMEOUT_SECONDS = 8.0
    TURN_TOLERANCE = 0.18

    # Set this to None to disable automatic return-home.
    MISSION_DURATION_SECONDS = None
    HOME_TOLERANCE = 0.6

    def __init__(self):
        super().__init__()
        self.time_step = int(self.getBasicTimeStep())

        self.building_model = None
        self.last_building_mask = None
        self.last_building_confidence = 0.0
        self.last_ai_time = -self.AI_UPDATE_INTERVAL

        # Keep the flight controller operational if Ultralytics or best.pt is
        # unavailable. In that case, navigation safely falls back to LiDAR.
        if self.ENABLE_AI_DURING_COLLECTION:
            try:
                from ultralytics import YOLO

                model_path = os.path.join(os.path.dirname(__file__), "best.pt")
                if os.path.exists(model_path):
                    self.building_model = YOLO(model_path)
                    print(f"AI building model loaded: {model_path}")
                else:
                    print(f"AI disabled: model not found at {model_path}")
            except ImportError:
                print(
                    "AI disabled: install the 'ultralytics' package "
                    "for this Python interpreter"
                )

        self.camera = self.getDevice("camera")
        self.imu = self.getDevice("inertial unit")
        self.gps = self.getDevice("gps")
        self.gyro = self.getDevice("gyro")
        self.lidar = self.getDevice("lidar_360")

        required_devices = {
            "camera": self.camera,
            "inertial unit": self.imu,
            "gps": self.gps,
            "gyro": self.gyro,
            "lidar_360": self.lidar,
        }
        missing = [name for name, device in required_devices.items() if device is None]
        if missing:
            raise RuntimeError("Missing Webots devices: " + ", ".join(missing))

        self.camera.enable(self.time_step)
        if not self.camera.hasRecognition():
            raise RuntimeError(
                "The Mavic camera needs a Recognition node before dataset collection."
            )
        self.camera.recognitionEnable(self.time_step)
        self.camera.enableRecognitionSegmentation()
        self.imu.enable(self.time_step)
        self.gps.enable(self.time_step)
        self.gyro.enable(self.time_step)
        self.lidar.enable(self.time_step)

        self.front_left_motor = self.getDevice("front left propeller")
        self.front_right_motor = self.getDevice("front right propeller")
        self.rear_left_motor = self.getDevice("rear left propeller")
        self.rear_right_motor = self.getDevice("rear right propeller")
        self.camera_pitch_motor = self.getDevice("camera pitch")
        self.camera_roll_motor = self.getDevice("camera roll")
        self.camera_yaw_motor = self.getDevice("camera yaw")

        # Limit how quickly the gimbal moves.
        self.camera_pitch_motor.setVelocity(0.5)
        self.camera_roll_motor.setVelocity(0.5)
        self.camera_yaw_motor.setVelocity(0.5)

        # Building is on the drone's right.
        self.camera_yaw_motor.setPosition(-math.pi / 2.0)

        # Look approximately level at the building facade.
        self.camera_pitch_motor.setPosition(0.1)
        self.camera_roll_motor.setPosition(0.0)

        self.motors = [
            self.front_left_motor,
            self.front_right_motor,
            self.rear_left_motor,
            self.rear_right_motor,
        ]
        for motor in self.motors:
            motor.setPosition(float("inf"))
            motor.setVelocity(1.0)

        self.state = FlightState.TAKEOFF
        self.state_start_time = self.getTime()
        self.state_start_position = None
        self.home_position = None
        self.mission_start_time = None

        self.turn_target_yaw = 0.0
        self.turn_next_state = FlightState.FOLLOW_WALL
        self.search_phase = "TURN"
        self.filtered_right_distance = None
        self.last_status_time = -1.0
        self.last_capture_time = -self.CAPTURE_INTERVAL_SECONDS
        self.sample_number = 0

        self.dataset_root = os.path.join(
            os.path.dirname(__file__), "building_dataset"
        )
        for split in ("train", "val"):
            os.makedirs(
                os.path.join(self.dataset_root, "images", split),
                exist_ok=True,
            )
            os.makedirs(
                os.path.join(self.dataset_root, "labels", split),
                exist_ok=True,
            )
            if self.SAVE_MASK_PREVIEWS:
                os.makedirs(
                    os.path.join(self.dataset_root, "masks", split),
                    exist_ok=True,
                )

        self.write_dataset_yaml()
        print(f"Dataset output: {self.dataset_root}")

    def get_camera_frame(self):
        width = self.camera.getWidth()
        height = self.camera.getHeight()
        image = self.camera.getImage()

        if image is None:
            return None

        frame = np.frombuffer(image, dtype=np.uint8)
        frame = frame.reshape((height, width, 4))
        return frame[:, :, :3]

    def write_dataset_yaml(self):
        yaml_path = os.path.join(self.dataset_root, "building.yaml")
        yaml_text = (
            f"path: {self.dataset_root.replace(os.sep, '/')}\n"
            "train: images/train\n"
            "val: images/val\n\n"
            "names:\n"
            "  0: building\n"
        )
        with open(yaml_path, "w", encoding="utf-8") as yaml_file:
            yaml_file.write(yaml_text)

    def get_building_mask(self):
        segmentation = self.camera.getRecognitionSegmentationImage()
        if segmentation is None:
            return None

        width = self.camera.getWidth()
        height = self.camera.getHeight()
        image = np.frombuffer(segmentation, dtype=np.uint8)
        image = image.reshape((height, width, 4))

        # Webots camera buffers use BGRA. The building recognition color must
        # be red: recognitionColors [1 0 0].
        blue = image[:, :, 0]
        green = image[:, :, 1]
        red = image[:, :, 2]
        mask = (
            (red > 200)
            & (green < 80)
            & (blue < 80)
        )
        return (mask.astype(np.uint8) * 255)

    def mask_to_yolo_lines(self, mask):
        height, width = mask.shape
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        lines = []
        for contour in contours:
            if cv2.contourArea(contour) < self.MIN_POLYGON_AREA_PIXELS:
                continue

            epsilon = 0.002 * cv2.arcLength(contour, True)
            polygon = cv2.approxPolyDP(contour, epsilon, True)
            if len(polygon) < 3:
                continue

            coordinates = []
            for point in polygon[:, 0, :]:
                x = clamp(float(point[0]) / width, 0.0, 1.0)
                y = clamp(float(point[1]) / height, 0.0, 1.0)
                coordinates.extend((f"{x:.6f}", f"{y:.6f}"))

            lines.append("0 " + " ".join(coordinates))
        return lines

    def save_training_sample(self, frame, mask):
        if frame is None or mask is None:
            return

        split = (
            "val"
            if self.sample_number % self.VALIDATION_EVERY_N_SAMPLES == 0
            else "train"
        )
        stem = f"frame_{self.sample_number:06d}"
        image_path = os.path.join(
            self.dataset_root, "images", split, stem + ".jpg"
        )
        label_path = os.path.join(
            self.dataset_root, "labels", split, stem + ".txt"
        )

        if not cv2.imwrite(image_path, frame):
            raise RuntimeError(f"Could not write image: {image_path}")

        lines = self.mask_to_yolo_lines(mask)
        with open(label_path, "w", encoding="utf-8") as label_file:
            label_file.write("\n".join(lines))

        if self.SAVE_MASK_PREVIEWS:
            mask_path = os.path.join(
                self.dataset_root, "masks", split, stem + ".png"
            )
            cv2.imwrite(mask_path, mask)

        print(
            f"SAVED {split}/{stem}: "
            f"building_polygons={len(lines)}"
        )
        self.sample_number += 1

    def detect_building(self, frame):
        if self.building_model is None or frame is None:
            return None, 0.0

        results = self.building_model.predict(
            frame,
            imgsz=320,
            conf=0.40,
            verbose=False,
        )

        result = results[0]

        if result.masks is None or result.boxes is None or len(result.boxes) == 0:
            return None, 0.0

        masks = result.masks.data.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()

        best_index = int(np.argmax(confidences))
        return masks[best_index], float(confidences[best_index])

    def transition(self, new_state):
        if new_state != self.state:
            print(f"STATE: {self.state} -> {new_state}")
            self.state = new_state
            self.state_start_time = self.getTime()

    def begin_left_turn(self, yaw, next_state=FlightState.FOLLOW_WALL):
        self.turn_target_yaw = normalize_angle(yaw + math.pi / 2.0)
        self.turn_next_state = next_state
        self.transition(FlightState.TURN_LEFT)

    def read_lidar_sectors(self):
        # A multi-layer Lidar returns one range image per vertical layer. The
        # middle layer is used for horizontal navigation.
        layer = self.lidar.getNumberOfLayers() // 2
        ranges = self.lidar.getLayerRangeImage(layer)
        scan_size = len(ranges)

        if scan_size < 12:
            raise RuntimeError("LiDAR horizontal resolution is too small")

        minimum = self.lidar.getMinRange()
        maximum = self.lidar.getMaxRange()

        # Webots cylindrical scans normally place forward at the center.
        front_center = scan_size // 2
        front_right_center = 5 * scan_size // 8
        rear_right_center = 7 * scan_size // 8
        front_half_width = max(2, scan_size // 36)
        side_half_width = max(2, scan_size // 72)

        front_values = ranges[
            front_center - front_half_width : front_center + front_half_width
        ]
        front_right_values = ranges[
            front_right_center - side_half_width :
            front_right_center + side_half_width
        ]
        rear_right_values = ranges[
            rear_right_center - side_half_width :
            rear_right_center + side_half_width
        ]

        front_distance = minimum_valid_range(front_values, minimum, maximum)
        front_right_distance = minimum_valid_range(
            front_right_values, minimum, maximum
        )
        rear_right_distance = minimum_valid_range(
            rear_right_values, minimum, maximum
        )
        return front_distance, front_right_distance, rear_right_distance

    def filtered_right(self, right_distance):
        if not math.isfinite(right_distance):
            self.filtered_right_distance = None
            return float("inf")

        if self.filtered_right_distance is None:
            self.filtered_right_distance = right_distance
        else:
            alpha = 0.25
            self.filtered_right_distance = (
                alpha * right_distance
                + (1.0 - alpha) * self.filtered_right_distance
            )
        return self.filtered_right_distance

    def calculate_wall_angle(self, front_right_distance, rear_right_distance):
        if not (
            math.isfinite(front_right_distance)
            and math.isfinite(rear_right_distance)
        ):
            return None

        front_angle = -math.pi / 4.0
        rear_angle = -3.0 * math.pi / 4.0
        front_x = front_right_distance * math.cos(front_angle)
        front_y = front_right_distance * math.sin(front_angle)
        rear_x = rear_right_distance * math.cos(rear_angle)
        rear_y = rear_right_distance * math.sin(rear_angle)

        return normalize_angle(
            math.atan2(front_y - rear_y, front_x - rear_x)
        )

    def wall_controller(self, wall_angle, right_distance):
        if wall_angle is None:
            return 0.0

        if abs(wall_angle) < self.WALL_ANGLE_DEADBAND:
            angle_correction = 0.0
        else:
            angle_correction = self.WALL_ANGLE_GAIN * wall_angle

        distance_correction = 0.0
        if math.isfinite(right_distance):
            distance_error = self.TARGET_WALL_DISTANCE - right_distance
            if abs(distance_error) >= self.WALL_DISTANCE_DEADBAND:
                distance_correction = self.WALL_DISTANCE_GAIN * distance_error

        return clamp(
            angle_correction + distance_correction,
            -self.MAX_WALL_YAW,
            self.MAX_WALL_YAW,
        )
    
    def analyze_building_mask(self, mask):
        if mask is None:
            return {
                "detected": False,
                "left": 0.0,
                "center": 0.0,
                "right": 0.0,
            }

        height, width = mask.shape

        left = np.mean(mask[:, :width // 3])
        center = np.mean(mask[:, width // 3:2 * width // 3])
        right = np.mean(mask[:, 2 * width // 3:])

        return {
            "detected": np.mean(mask) > 0.05,
            "left": float(left),
            "center": float(center),
            "right": float(right),
        }
    
    def state_machine(
        self,
        x_pos,
        y_pos,
        altitude,
        yaw,
        front_distance,
        front_right_distance,
        rear_right_distance,
        right_distance,
        building,
        ai_reliable,
    ):
        """Return roll, pitch and yaw disturbances for the current state."""
        roll_disturbance = 0.0
        pitch_disturbance = 0.0
        yaw_disturbance = 0.0

        if self.home_position is None:
            self.home_position = [x_pos, y_pos]

        if self.state == FlightState.TAKEOFF:
            if altitude >= self.TARGET_ALTITUDE - 0.2:
                self.mission_start_time = self.getTime()
                self.transition(FlightState.FOLLOW_WALL)

        elif self.state == FlightState.FOLLOW_WALL:

            # LiDAR always has authority over immediate collision avoidance.
            if front_distance < self.FRONT_CRITICAL_DISTANCE:
                self.begin_left_turn(yaw)

            # Both sensors indicate that the building is ahead.
            elif (
                front_distance < self.FRONT_WARNING_DISTANCE
                and ai_reliable
                and building["center"] > 0.35
            ):
                self.begin_left_turn(yaw)

            # LiDAR lost the right wall and AI cannot see the building on the right.
            elif (
                (not math.isfinite(right_distance)
                 or right_distance > self.WALL_LOST_DISTANCE)
                and not (ai_reliable and building["right"] >= 0.10)
            ):
                self.state_start_position = [x_pos, y_pos]
                self.turn_target_yaw = yaw
                self.transition(FlightState.CORNER_ADVANCE)

            else:
                # Existing parallel wall-following controller remains here.
                wall_angle = self.calculate_wall_angle(
                    front_right_distance,
                    rear_right_distance,
                )

                yaw_disturbance = self.wall_controller(
                    wall_angle,
                    right_distance,
                )

                pitch_disturbance = self.WALL_FORWARD_COMMAND

        elif self.state == FlightState.TURN_LEFT:
            pitch_disturbance = 0.0
            yaw_error = normalize_angle(self.turn_target_yaw - yaw)
            yaw_disturbance = clamp(
                0.35 * yaw_error,
                -self.MAX_YAW_DISTURBANCE,
                self.MAX_YAW_DISTURBANCE,
            )

            if abs(yaw_error) <= self.TURN_TOLERANCE:
                self.transition(self.turn_next_state)

        elif self.state == FlightState.CORNER_ADVANCE:
            if front_distance < self.FRONT_CRITICAL_DISTANCE:
                self.begin_left_turn(yaw)
            else:
                # Hold the heading used when the corner was detected.
                yaw_error = normalize_angle(self.turn_target_yaw - yaw)
                yaw_disturbance = clamp(
                    0.35 * yaw_error,
                    -self.MAX_YAW_DISTURBANCE,
                    self.MAX_YAW_DISTURBANCE,
                )
                pitch_disturbance = -0.20

                distance = math.hypot(
                    x_pos - self.state_start_position[0],
                    y_pos - self.state_start_position[1],
                )
                if distance >= self.CORNER_ADVANCE_DISTANCE:
                    self.turn_target_yaw = normalize_angle(yaw - math.pi / 2.0)
                    self.search_phase = "TURN"
                    self.transition(FlightState.SEARCH_RIGHT)

        elif self.state == FlightState.SEARCH_RIGHT:
            if front_distance < self.FRONT_CRITICAL_DISTANCE:
                self.begin_left_turn(yaw)
            elif self.search_phase == "TURN":
                yaw_error = normalize_angle(self.turn_target_yaw - yaw)
                yaw_disturbance = clamp(
                    0.35 * yaw_error,
                    -self.MAX_YAW_DISTURBANCE,
                    self.MAX_YAW_DISTURBANCE,
                )
                if abs(yaw_error) <= self.TURN_TOLERANCE:
                    self.search_phase = "REACQUIRE"
                    self.state_start_time = self.getTime()
            else:
                if (
                    math.isfinite(right_distance)
                    and right_distance <= self.WALL_LOST_DISTANCE
                ):
                    self.transition(FlightState.FOLLOW_WALL)
                else:
                    # Move slowly while curving right until the wall is found.
                    pitch_disturbance = -0.15
                    yaw_disturbance = -0.10

                    if (
                        self.getTime() - self.state_start_time
                        >= self.SEARCH_TIMEOUT_SECONDS
                    ):
                        print("Right wall not reacquired; hovering for safety")
                        self.transition(FlightState.HOVER)

        elif self.state == FlightState.RETURN_HOME:
            delta_x = self.home_position[0] - x_pos
            delta_y = self.home_position[1] - y_pos
            distance_home = math.hypot(delta_x, delta_y)

            if distance_home <= self.HOME_TOLERANCE:
                self.transition(FlightState.HOVER)
            elif front_distance < self.FRONT_CRITICAL_DISTANCE:
                pitch_disturbance = 0.0
                yaw_disturbance = self.MAX_YAW_DISTURBANCE
            else:
                desired_yaw = math.atan2(delta_y, delta_x)
                yaw_error = normalize_angle(desired_yaw - yaw)
                yaw_disturbance = clamp(
                    0.8 * yaw_error,
                    -self.MAX_YAW_DISTURBANCE,
                    self.MAX_YAW_DISTURBANCE,
                )

                # Rotate toward home before applying forward motion.
                if abs(yaw_error) < 0.45:
                    pitch_disturbance = -0.25

        elif self.state == FlightState.HOVER:
            roll_disturbance = 0.0
            pitch_disturbance = 0.0
            yaw_disturbance = 0.0

        return roll_disturbance, pitch_disturbance, yaw_disturbance

    

    def run(self):
        while self.step(self.time_step) != -1:
            roll, pitch, yaw = self.imu.getRollPitchYaw()
            x_pos, y_pos, altitude = self.gps.getValues()
            roll_acceleration, pitch_acceleration, _ = self.gyro.getValues()

            (
                front_distance,
                front_right_distance,
                rear_right_distance,
            ) = self.read_lidar_sectors()

            finite_right = [
                value
                for value in (front_right_distance, rear_right_distance)
                if math.isfinite(value)
            ]
            raw_right_distance = (
                sum(finite_right) / len(finite_right)
                if finite_right
                else float("inf")
            )
            right_distance = self.filtered_right(raw_right_distance)

            frame = self.get_camera_frame()

            # Start collecting after takeoff so the dataset is not dominated
            # by nearly identical ground-level images.
            if (
                self.state != FlightState.TAKEOFF
                and self.getTime() - self.last_capture_time
                >= self.CAPTURE_INTERVAL_SECONDS
            ):
                recognized_objects = (
                    self.camera.getRecognitionObjects()
                )

                print(
                    "Recognized objects:",
                    len(recognized_objects),
                )
                building_mask = self.get_building_mask()
                self.save_training_sample(frame, building_mask)
                self.last_capture_time = self.getTime()

            if self.getTime() - self.last_ai_time >= self.AI_UPDATE_INTERVAL:
                mask, confidence = self.detect_building(frame)

                self.last_building_mask = mask
                self.last_building_confidence = confidence
                self.last_ai_time = self.getTime()

            building_info = self.analyze_building_mask(
                self.last_building_mask
            )
            ai_reliable = (
                building_info["detected"]
                and self.last_building_confidence
                >= self.AI_CONFIDENCE_THRESHOLD
            )

            roll_disturbance, pitch_disturbance, yaw_disturbance = (
                self.state_machine(
                    x_pos,
                    y_pos,
                    altitude,
                    yaw,
                    front_distance,
                    front_right_distance,
                    rear_right_distance,
                    right_distance,
                    building_info,
                    ai_reliable,
                )
            )

            if self.getTime() - self.last_status_time >= 0.5:
                print(
                    f"state={self.state:15s} "
                    f"front={front_distance:5.2f} "
                    f"right={right_distance:5.2f} "
                    f"AI={self.last_building_confidence:4.2f} "
                    f"reliable={ai_reliable} "
                    f"position=({x_pos:5.2f}, {y_pos:5.2f}, {altitude:4.2f})"
                )
                self.last_status_time = self.getTime()

            roll_input = (
                self.K_ROLL_P * clamp(roll, -1.0, 1.0)
                + roll_acceleration
                + roll_disturbance
            )
            pitch_input = (
                self.K_PITCH_P * clamp(pitch, -1.0, 1.0)
                + pitch_acceleration
                + pitch_disturbance
            )
            yaw_input = yaw_disturbance

            altitude_error = clamp(
                self.TARGET_ALTITUDE
                - altitude
                + self.K_VERTICAL_OFFSET,
                -1.0,
                1.0,
            )
            vertical_input = self.K_VERTICAL_P * pow(altitude_error, 3.0)

            front_left_input = (
                self.K_VERTICAL_THRUST
                + vertical_input
                - yaw_input
                + pitch_input
                - roll_input
            )
            front_right_input = (
                self.K_VERTICAL_THRUST
                + vertical_input
                + yaw_input
                + pitch_input
                + roll_input
            )
            rear_left_input = (
                self.K_VERTICAL_THRUST
                + vertical_input
                + yaw_input
                - pitch_input
                - roll_input
            )
            rear_right_input = (
                self.K_VERTICAL_THRUST
                + vertical_input
                - yaw_input
                - pitch_input
                + roll_input
            )

            self.front_left_motor.setVelocity(front_left_input)
            self.front_right_motor.setVelocity(-front_right_input)
            self.rear_left_motor.setVelocity(-rear_left_input)
            self.rear_right_motor.setVelocity(rear_right_input)


robot = Mavic()
robot.run()
