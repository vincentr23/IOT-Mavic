"""inspection_drone controller with HTML robot window telemetry & soft landing."""

from controller import Robot
import json
import math
import os
import sys
import base64
import queue
import paho.mqtt.client as mqtt

try:
    import numpy as np
except ImportError:
    sys.exit("Warning: 'numpy' module not found.")

CLOCKWISE = 1
COUNTER_CLOCKWISE = -1


def clamp(value, value_min, value_max):
    return min(max(value, value_min), value_max)


class FlightMode:
    AUTO = "AUTO"
    HOVER = "HOVER"
    MANUAL = "MANUAL" 
    RETURN_HOME = "RETURN_HOME"
    LANDING = "LANDING"
    DISARMED = "DISARMED"


class Mavic(Robot):
    # Constants, empirically found.
    K_VERTICAL_THRUST = 68.5  # with this thrust, the drone lifts.
    # Vertical offset where the robot actually targets to stabilize itself.
    K_VERTICAL_OFFSET = 0.6
    K_VERTICAL_P = 3.0        # P constant of the vertical PID.
    K_ROLL_P = 50.0           # P constant of the roll PID.
    K_PITCH_P = 30.0          # P constant of the pitch PID.

    START_ZONE_RADIUS = 1.5
    START_ZONE_EXIT_RADIUS = 3.0

    ALTITUDE_STEP = 2.0
    MAX_TARGET_ALTITUDE = 12.0

    MAX_YAW_DISTURBANCE = 0.4
    MAX_PITCH_DISTURBANCE = -1

    TARGET_WALL_DISTANCE = 2.0
    WALL_DISTANCE_DEADBAND = 0.15

    WALL_YAW_GAIN = 0.25
    WALL_FORWARD_COMMAND = -0.35

    FRONT_WARNING_DISTANCE = 3.5
    FRONT_CRITICAL_DISTANCE = 1.5

    # Soft-landing and return-home thresholds
    LANDING_DESCENT_SPEED = 0.5
    GROUND_ALTITUDE_THRESHOLD = 0.14
    HOME_TOLERANCE = 0.6

    # Wall-alignment configuration.
    WALL_ALIGNMENT_GAIN = 0.08
    WALL_ALIGNMENT_DEADBAND = 0.15
    MAX_ALIGNMENT_YAW = 0.12

    # Change to -1 if the drone turns the wrong direction.
    WALL_ALIGNMENT_DIRECTION = 1.0

    # Change to -1 if the right side of your LiDAR is on the
    # lower-index half of the range image.
    LIDAR_RIGHT_INDEX_SIGN = 1

    # Stuck-detection configuration
    STUCK_CHECK_TIME = 5.0
    STUCK_MIN_MOVEMENT = 0.25

    BACKUP_DISTANCE = 2.0
    BACKUP_COMMAND = 1.0       # Positive pitch moves backward
    BACKUP_TIMEOUT = 8.0
    RECOVERY_TURN_COMMAND = 0.30
    RECOVERY_TURN_TIME = 2.0

    CORNER_FORWARD_COMMAND = -0.12
    CORNER_YAW_COMMAND = -0.14
    CORNER_ARC_TIME = 4.0

    # YOLOE configuration
    YOLOE_ENABLED = True
    YOLOE_MODEL = "yoloe-26s-seg.pt"
    YOLOE_PROMPTS = ["building", "building facade", "exterior wall"]
    YOLOE_CONFIDENCE = 0.20
    YOLOE_IMAGE_SIZE = 640
    YOLOE_UPDATE_INTERVAL = 1.0
    SAVE_YOLOE_PREVIEWS = False
    YOLOE_PREVIEW_INTERVAL = 2.0
    target_precision = 0.5

    MQTT_BROKER = "127.0.0.1"
    MQTT_PORT = 1883

    DEVICE_ID = "mavic01"

    MQTT_TELEMETRY_TOPIC = f"drone/{DEVICE_ID}/telemetry"
    MQTT_COMMAND_TOPIC = f"drone/{DEVICE_ID}/command"
    MQTT_STATUS_TOPIC = f"drone/{DEVICE_ID}/status"

    def __init__(self):
        Robot.__init__(self)

        self.time_step = int(self.getBasicTimeStep())

        self.start_xy = None
        self.has_left_start_zone = False
        self.lap_number = 0

        # Get and enable devices.
        self.camera = self.getDevice("camera")
        self.camera.enable(self.time_step)
        self.imu = self.getDevice("inertial unit")
        self.imu.enable(self.time_step)
        self.gps = self.getDevice("gps")
        self.gps.enable(self.time_step)
        self.gyro = self.getDevice("gyro")
        self.gyro.enable(self.time_step)
        self.lidar = self.getDevice("lidar_360")
        self.lidar.enable(self.time_step)
        self.lidar.enablePointCloud()

        self.front_left_motor = self.getDevice("front left propeller")
        self.front_right_motor = self.getDevice("front right propeller")
        self.rear_left_motor = self.getDevice("rear left propeller")
        self.rear_right_motor = self.getDevice("rear right propeller")
        self.camera_pitch_motor = self.getDevice("camera pitch")
        self.camera_yaw_motor = self.getDevice("camera yaw")
        self.camera_roll_motor = self.getDevice("camera roll")

        self.camera_pitch_motor.setVelocity(0.5)
        self.camera_yaw_motor.setVelocity(0.5)
        self.camera_roll_motor.setVelocity(0.5)

        # Look level rather than downward.
        self.camera_pitch_motor.setPosition(0.0)
        self.camera_roll_motor.setPosition(0.0)

        # Look toward the building on the right.
        self.camera_yaw_motor.setPosition(-math.pi / 2.0)
        motors = [
            self.front_left_motor,
            self.front_right_motor,
            self.rear_left_motor,
            self.rear_right_motor,
        ]
        for motor in motors:
            motor.setPosition(float("inf"))
            motor.setVelocity(1)

        self.current_pose = 6 * [0]  # X, Y, Z, yaw, pitch, roll
        self.target_position = [0, 0, 0]
        self.target_index = 0
        self.target_altitude = 2.0

        self.flight_mode = FlightMode.AUTO
        self.landing_target_altitude = 0.0

        # Manual control state
        self.manual_roll = 0.0
        self.manual_pitch = 0.0
        self.manual_yaw = 0.0
        self.last_manual_cmd_time = 0.0
        self.MANUAL_TIMEOUT = 0.5  # Seconds before auto-stopping if signal drops

        self.avoidance_state = "NORMAL"
        self.avoidance_direction = CLOCKWISE
        self.avoidance_yaw = 0.0
        self.bypass_start_position = None
        self.filtered_right_distance = None

        # YOLOE initialization
        self.yoloe_model = None
        self.last_yoloe_time = -self.YOLOE_UPDATE_INTERVAL
        self.last_yoloe_preview_time = -self.YOLOE_PREVIEW_INTERVAL
        self.yoloe_detected = False
        self.yoloe_confidence = 0.0
        self.yoloe_coverage = 0.0
        self.yoloe_preview_number = 0
        self.yoloe_preview_directory = os.path.join(
            os.path.dirname(__file__), "yoloe_previews"
        )

        if self.SAVE_YOLOE_PREVIEWS:
            os.makedirs(self.yoloe_preview_directory, exist_ok=True)

        self.initialize_yoloe()

        self.mqtt_command_queue = queue.Queue()

        self.mqtt_client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"{self.DEVICE_ID}-controller",
        )

        self.mqtt_client.on_connect = self.on_mqtt_connect
        self.mqtt_client.on_disconnect = self.on_mqtt_disconnect
        self.mqtt_client.on_message = self.on_mqtt_message

        self.mqtt_client.will_set(
            self.MQTT_STATUS_TOPIC,
            payload=json.dumps({
                "device_id": self.DEVICE_ID,
                "status": "offline",
            }),
            qos=1,
            retain=True,
        )

        try:
            self.mqtt_client.connect(
                self.MQTT_BROKER,
                self.MQTT_PORT,
                keepalive=30,
            )

            self.mqtt_client.loop_start()

        except Exception as error:
            print("MQTT connection failed:", error)

        self.recovery_state = "NORMAL"

        self.stuck_reference_position = None
        self.stuck_reference_time = self.getTime()

        self.backup_start_position = None
        self.backup_start_time = 0.0

        self.last_wall_seen_time = self.getTime()

    def initialize_yoloe(self):
        if not self.YOLOE_ENABLED:
            print("YOLOE disabled by configuration")
            return

        try:
            from ultralytics import YOLOE

            print(f"Loading YOLOE model: {self.YOLOE_MODEL}")
            self.yoloe_model = YOLOE(self.YOLOE_MODEL)
            self.yoloe_model.set_classes(self.YOLOE_PROMPTS)
            print(f"YOLOE prompts: {self.YOLOE_PROMPTS}")
        except Exception as error:
            self.yoloe_model = None
            print(f"WARNING: YOLOE could not be initialized: {error}")

    def get_camera_frame(self):
        """Convert the Webots BGRA camera buffer to a BGR NumPy image."""
        image = self.camera.getImage()
        if image is None:
            return None

        width = self.camera.getWidth()
        height = self.camera.getHeight()
        frame = np.frombuffer(image, dtype=np.uint8)
        frame = frame.reshape((height, width, 4))
        return frame[:, :, :3].copy()
    
    def get_encoded_camera_frame(self):
        frame = self.get_camera_frame()
        if frame is None:
            return None

        try:
            import cv2

            resized = cv2.resize(frame, (320, 180))
            success, buffer = cv2.imencode(
                ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 70]
            )
            if success:
                return base64.b64encode(buffer).decode("ascii")
        except ImportError:
            try:
                from io import BytesIO
                from PIL import Image

                # Convert BGR to RGB for PIL
                rgb = frame[:, :, ::-1]
                img = Image.fromarray(rgb).resize((320, 180))
                buf = BytesIO()
                img.save(buf, format="JPEG", quality=70)
                return base64.b64encode(buf.getvalue()).decode("ascii")
            except ImportError:
                pass

        return None

    def update_yoloe(self):
        """Run zero-shot building segmentation at a limited update rate."""
        if self.yoloe_model is None:
            return

        if self.getTime() - self.last_yoloe_time < self.YOLOE_UPDATE_INTERVAL:
            return

        self.last_yoloe_time = self.getTime()
        frame = self.get_camera_frame()
        if frame is None:
            return

        try:
            result = self.yoloe_model.predict(
                frame,
                imgsz=self.YOLOE_IMAGE_SIZE,
                conf=self.YOLOE_CONFIDENCE,
                verbose=False,
            )[0]

            if result.boxes is None or len(result.boxes) == 0:
                self.yoloe_detected = False
                self.yoloe_confidence = 0.0
                self.yoloe_coverage = 0.0
                return

            confidences = result.boxes.conf.cpu().numpy()
            self.yoloe_confidence = float(np.max(confidences))
            self.yoloe_detected = self.yoloe_confidence >= self.YOLOE_CONFIDENCE

            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()
                keep = confidences >= self.YOLOE_CONFIDENCE
                combined_mask = np.any(masks[keep] > 0.5, axis=0)
                self.yoloe_coverage = float(np.mean(combined_mask))
            else:
                self.yoloe_coverage = 0.0

            if (
                self.SAVE_YOLOE_PREVIEWS
                and self.getTime() - self.last_yoloe_preview_time
                >= self.YOLOE_PREVIEW_INTERVAL
            ):
                try:
                    preview = result.plot()
                    filename = os.path.join(
                        self.yoloe_preview_directory,
                        f"detection_{self.yoloe_preview_number:05d}.jpg",
                    )
                    self.yoloe_preview_number += 1
                    self.last_yoloe_preview_time = self.getTime()
                    print(f"YOLOE preview saved: {filename}")
                except Exception as preview_error:
                    print(f"WARNING: YOLOE preview not saved: {preview_error}")
                    self.SAVE_YOLOE_PREVIEWS = False

        except Exception as error:
            print(f"WARNING: YOLOE inference disabled: {error}")
            self.yoloe_model = None
            self.yoloe_detected = False
            self.yoloe_confidence = 0.0
            self.yoloe_coverage = 0.0

    def on_mqtt_connect(
        self,
        client,
        userdata,
        flags,
        reason_code,
        properties,
    ):
        print("MQTT connected:", reason_code)

        client.subscribe(
            self.MQTT_COMMAND_TOPIC,
            qos=1,
        )

        client.publish(
            self.MQTT_STATUS_TOPIC,
            payload=json.dumps({
                "device_id": self.DEVICE_ID,
                "status": "online",
            }),
            qos=1,
            retain=True,
        )


    def on_mqtt_disconnect(
        self,
        client,
        userdata,
        disconnect_flags,
        reason_code,
        properties,
    ):
        print("MQTT disconnected:", reason_code)


    def on_mqtt_message(
        self,
        client,
        userdata,
        message,
    ):
        try:
            data = json.loads(
                message.payload.decode("utf-8")
            )

            print(
                "MQTT COMMAND RECEIVED:",
                message.topic,
                data,
            )

            # The MQTT callback runs in another thread.
            # Let the Webots loop apply the actual command.
            self.mqtt_command_queue.put(data)

        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            print("Invalid MQTT command:", error)

    def process_mqtt_commands(self, current_altitude):
        while True:
            try:
                data = self.mqtt_command_queue.get_nowait()
            except queue.Empty:
                break

            command = data.get("command")

            if command == "POWER_ON":
                if self.target_altitude < 1.0:
                    self.target_altitude = 2.0

                self.flight_mode = FlightMode.AUTO

            elif command == "POWER_OFF":
                if current_altitude <= self.GROUND_ALTITUDE_THRESHOLD:
                    self.flight_mode = FlightMode.DISARMED
                else:
                    self.landing_target_altitude = current_altitude
                    self.flight_mode = FlightMode.LANDING

            elif command == "HOVER":
                if self.flight_mode not in (
                    FlightMode.DISARMED,
                    FlightMode.LANDING,
                ):
                    self.flight_mode = FlightMode.HOVER

            elif command == "RETURN_HOME":
                if self.flight_mode not in (
                    FlightMode.DISARMED,
                    FlightMode.LANDING,
                ):
                    self.flight_mode = FlightMode.RETURN_HOME

            elif command == "RESUME":
                if self.flight_mode not in (
                    FlightMode.DISARMED,
                    FlightMode.LANDING,
                ):
                    self.manual_roll = 0.0
                    self.manual_pitch = 0.0
                    self.manual_yaw = 0.0
                    self.flight_mode = FlightMode.AUTO

            elif command == "MOVE":
                if self.flight_mode not in (
                    FlightMode.DISARMED,
                    FlightMode.LANDING,
                ):
                    self.flight_mode = FlightMode.MANUAL
                    self.manual_roll = clamp(float(data.get("roll", 0.0)), -1.0, 1.0)
                    self.manual_pitch = clamp(float(data.get("pitch", 0.0)), -1.0, 1.0)
                    self.manual_yaw = clamp(float(data.get("yaw", 0.0)), -1.0, 1.0)
                    self.last_manual_cmd_time = self.getTime()

                    # Optional relative altitude nudge
                    alt_delta = float(data.get("alt_delta", 0.0))
                    if alt_delta != 0.0:
                        self.target_altitude = clamp(
                            self.target_altitude + alt_delta,
                            0.5,
                            self.MAX_TARGET_ALTITUDE,
                        )

            if "target_altitude" in data:
                self.target_altitude = clamp(
                    float(data["target_altitude"]),
                    0.5,
                    self.MAX_TARGET_ALTITUDE,
                )

            print("Flight mode:", self.flight_mode)
                
    def set_position(self, pos):
        self.current_pose = pos

    def lidar_sector_distance(
    self,
    ranges,
    angle_degrees,
    half_width_degrees=8.0,
    ):
        """
        Returns a noise-resistant distance around an angle.

        0 degrees: forward
        90 degrees: right
        180 degrees: backward
        """

        scan_size = len(ranges)
        front_index = scan_size // 2

        indexes_per_degree = (
            scan_size / 360.0
        )

        center_index = int(
            front_index
            + self.LIDAR_RIGHT_INDEX_SIGN
            * angle_degrees
            * indexes_per_degree
        )

        half_width = max(
            1,
            int(
                half_width_degrees
                * indexes_per_degree
            ),
        )

        minimum_range = self.lidar.getMinRange()
        maximum_range = self.lidar.getMaxRange()

        valid_values = []

        for offset in range(
            -half_width,
            half_width + 1,
        ):
            index = (
                center_index + offset
            ) % scan_size

            distance = ranges[index]

            if (
                math.isfinite(distance)
                and minimum_range
                <= distance
                <= maximum_range
            ):
                valid_values.append(distance)

        if not valid_values:
            return float("inf")

        # Median is more stable than minimum for alignment.
        return float(
            np.median(valid_values)
        )
    def orient_parallel_to_wall(self, ranges):
        """
        Returns:
            yaw_command,
            aligned,
            front_right_distance,
            rear_right_distance
        """

        front_right_distance = (
            self.lidar_sector_distance(
                ranges,
                angle_degrees=60.0,
            )
        )

        rear_right_distance = (
            self.lidar_sector_distance(
                ranges,
                angle_degrees=120.0,
            )
        )

        if (
            not math.isfinite(
                front_right_distance
            )
            or not math.isfinite(
                rear_right_distance
            )
        ):
            return (
                0.0,
                False,
                front_right_distance,
                rear_right_distance,
            )

        alignment_error = (
            front_right_distance
            - rear_right_distance
        )

        aligned = (
            abs(alignment_error)
            <= self.WALL_ALIGNMENT_DEADBAND
        )

        if aligned:
            yaw_command = 0.0
        else:
            yaw_command = clamp(
                self.WALL_ALIGNMENT_DIRECTION
                * self.WALL_ALIGNMENT_GAIN
                * alignment_error,
                -self.MAX_ALIGNMENT_YAW,
                self.MAX_ALIGNMENT_YAW,
            )

        return (
            yaw_command,
            aligned,
            front_right_distance,
            rear_right_distance,
        )

    def minimum_valid_range(self, values, minimum, maximum):
        valid = [
            value
            for value in values
            if math.isfinite(value) and minimum <= value <= maximum
        ]
        return min(valid) if valid else float("inf")

    def normalize_angle(self, angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    def process_window_messages(self, current_altitude):
        while True:
            message = self.wwiReceiveText()
            # Webots returns an empty string when the queue is empty.
            if not message:
                break
            print("RECEIVED FROM WINDOW:", message)  # <--- Add this line
            try:
                data = json.loads(message)
                if "command" in data:
                    cmd = data["command"]
                    if cmd == "POWER_ON":
                        if self.flight_mode in (FlightMode.DISARMED, FlightMode.LANDING):
                            if self.target_altitude < 1.0:
                                self.target_altitude = 2.0
                            self.flight_mode = FlightMode.AUTO
                    elif cmd == "POWER_OFF":
                        if self.flight_mode not in (FlightMode.DISARMED, FlightMode.LANDING):
                            if current_altitude <= self.GROUND_ALTITUDE_THRESHOLD:
                                self.flight_mode = FlightMode.DISARMED
                            else:
                                self.landing_target_altitude = current_altitude
                                self.flight_mode = FlightMode.LANDING
                    elif cmd == "RETURN_HOME" and self.flight_mode not in (FlightMode.DISARMED, FlightMode.LANDING):
                        self.flight_mode = FlightMode.RETURN_HOME
                    elif cmd == "HOVER" and self.flight_mode not in (FlightMode.DISARMED, FlightMode.LANDING):
                        self.flight_mode = FlightMode.HOVER
                    elif cmd == "RESUME" and self.flight_mode not in (FlightMode.DISARMED, FlightMode.LANDING):
                        self.flight_mode = FlightMode.AUTO
                if "target_altitude" in data:
                    self.target_altitude = clamp(
                        float(data["target_altitude"]), 0.5, self.MAX_TARGET_ALTITUDE
                    )
            except json.JSONDecodeError:
                pass

    def send_window_telemetry(
        self,
        x_pos,
        y_pos,
        altitude,
        yaw,
        front,
        left,
        right,
    ):
        def clean_float(value):
            if not math.isfinite(value):
                return None

            return round(value, 3)

        payload = {
            "device_id": self.DEVICE_ID,
            "mode": self.flight_mode,
            "lap": self.lap_number,
            "x": round(x_pos, 2),
            "y": round(y_pos, 2),
            "alt": round(altitude, 2),
            "target_alt": round(self.target_altitude, 2),
            "yaw": round(yaw, 3),
            "front": clean_float(front),
            "left": clean_float(left),
            "right": clean_float(right),
            "yoloe_detected": self.yoloe_detected,
            "yoloe_conf": round(self.yoloe_confidence, 2),
            "yoloe_cov": round(self.yoloe_coverage, 2),
            "image": self.get_encoded_camera_frame(),
        }

        encoded_payload = json.dumps(payload)

        result = self.mqtt_client.publish(
            self.MQTT_TELEMETRY_TOPIC,
            payload=encoded_payload,
            qos=0,
            retain=False,
        )

        if result.rc != mqtt.MQTT_ERR_SUCCESS:
            print("MQTT telemetry publish failed:", result.rc)
    def update_stuck_recovery(
        self,
        x_pos,
        y_pos,
        altitude,
        roll_disturbance,
        pitch_disturbance,
        yaw_disturbance,
    ):
        """
        Detect when the drone is commanded to move but its GPS position
        has not changed. When stuck, reverse for two meters.
        """

        current_time = self.getTime()
        current_position = [x_pos, y_pos]

        # Dashboard flight modes always take priority over recovery.
        if self.flight_mode != FlightMode.AUTO:
            self.recovery_state = "NORMAL"
            self.stuck_reference_position = current_position
            self.stuck_reference_time = current_time
            self.backup_start_position = None

            return roll_disturbance, pitch_disturbance, yaw_disturbance

        # Do not declare the drone stuck while it is taking off.
        if altitude < self.target_altitude - 0.75:
            self.stuck_reference_position = current_position
            self.stuck_reference_time = current_time
            return roll_disturbance, pitch_disturbance, yaw_disturbance

        # ---------------------------------------------------------
        # BACKUP recovery
        # ---------------------------------------------------------
        if self.recovery_state == "BACKUP":
            distance_backed_up = math.hypot(
                x_pos - self.backup_start_position[0],
                y_pos - self.backup_start_position[1],
            )

            backup_elapsed = (
                current_time - self.backup_start_time
            )

            if (
                distance_backed_up >= self.BACKUP_DISTANCE
                or backup_elapsed >= self.BACKUP_TIMEOUT
            ):
                print(
                    f"Recovery completed: moved "
                    f"{distance_backed_up:.2f} m backward"
                )

                # Turn before resuming so the drone does not immediately
                # drive into the same obstruction again.
                self.recovery_state = "TURN"
                self.backup_start_time = current_time
                return 0.0, 0.0, self.RECOVERY_TURN_COMMAND

            print(
                f"RECOVERY: backing up "
                f"{distance_backed_up:.2f}/"
                f"{self.BACKUP_DISTANCE:.2f} m"
            )

            # Completely override normal wall-following commands.
            return 0.0, self.BACKUP_COMMAND, 0.0

        if self.recovery_state == "TURN":
            if current_time - self.backup_start_time >= self.RECOVERY_TURN_TIME:
                print("Recovery turn complete; resuming AUTO")
                self.recovery_state = "NORMAL"
                self.stuck_reference_position = current_position
                self.stuck_reference_time = current_time
                self.backup_start_position = None
                return 0.0, 0.0, 0.0

            return 0.0, 0.0, self.RECOVERY_TURN_COMMAND

        # ---------------------------------------------------------
        # NORMAL stuck detection
        # ---------------------------------------------------------
        if self.stuck_reference_position is None:
            self.stuck_reference_position = current_position
            self.stuck_reference_time = current_time

            return roll_disturbance, pitch_disturbance, yaw_disturbance

        check_elapsed = (
            current_time - self.stuck_reference_time
        )

        if check_elapsed < self.STUCK_CHECK_TIME:
            return roll_disturbance, pitch_disturbance, yaw_disturbance

        distance_moved = math.hypot(
            x_pos - self.stuck_reference_position[0],
            y_pos - self.stuck_reference_position[1],
        )

        if distance_moved < self.STUCK_MIN_MOVEMENT:
            print(
                f"DRONE STUCK: moved only {distance_moved:.2f} m "
                f"in {check_elapsed:.1f} seconds"
            )
            print("Starting two-meter backup recovery")

            self.recovery_state = "BACKUP"
            self.backup_start_position = current_position
            self.backup_start_time = current_time

            return 0.0, self.BACKUP_COMMAND, 0.0

        # The drone moved normally. Begin a new monitoring interval.
        self.stuck_reference_position = current_position
        self.stuck_reference_time = current_time

        return roll_disturbance, pitch_disturbance, yaw_disturbance

    def run(self):
        roll_disturbance = 0.0
        pitch_disturbance = 0.0
        yaw_disturbance = 0.0
        self.target_altitude = 2.0
        last_status_time = -1.0
        last_ui_time = -1.0
        while self.step(self.time_step) != -1:
            roll_disturbance = 0.0
            pitch_disturbance = 0.0
            yaw_disturbance = 0.0
            # Read flight sensors.
            roll, pitch, yaw = self.imu.getRollPitchYaw()
            x_pos, y_pos, altitude = self.gps.getValues()
            # Handle UI button and slider inputs.
            self.process_mqtt_commands(altitude)
            # Record the initial XY position once.
            if self.start_xy is None:
                self.start_xy = [x_pos, y_pos]
                print(f"Starting XY recorded: ({x_pos:.2f}, {y_pos:.2f})")
            distance_from_start = math.hypot(
                x_pos - self.start_xy[0],
                y_pos - self.start_xy[1],
            )
            # Lap detector (only active during AUTO wall-following).
            if self.flight_mode == FlightMode.AUTO:
                if distance_from_start >= self.START_ZONE_EXIT_RADIUS:
                    self.has_left_start_zone = True
                elif (
                    distance_from_start <= self.START_ZONE_RADIUS
                    and self.has_left_start_zone
                ):
                    previous_altitude = self.target_altitude
                    self.target_altitude = min(
                        self.target_altitude + self.ALTITUDE_STEP,
                        self.MAX_TARGET_ALTITUDE,
                    )
                    self.has_left_start_zone = False
                    self.lap_number += 1
                    print(
                        f"Lap {self.lap_number} complete. "
                        f"Target altitude changed from "
                        f"{previous_altitude:.1f} m to "
                        f"{self.target_altitude:.1f} m"
                    )
            roll_acceleration, pitch_acceleration, _ = self.gyro.getValues()
            self.set_position([x_pos, y_pos, altitude, roll, pitch, yaw])
            # YOLOE runs independently from navigation.
            self.update_yoloe()
            # Read LiDAR.
            ranges = self.lidar.getRangeImage()
            (
                alignment_yaw,
                wall_aligned,
                front_right_distance,
                rear_right_distance,
            ) = self.orient_parallel_to_wall(
                ranges
            )
            scan_size = len(ranges)
            minimum_range = self.lidar.getMinRange()
            maximum_range = self.lidar.getMaxRange()
            front_center = scan_size // 2
            front_half_width = scan_size // 12  # 30 degrees each side
            front_values = ranges[
                front_center - front_half_width : front_center + front_half_width
            ]
            left_values = ranges[scan_size // 8 : 3 * scan_size // 8]
            right_values = ranges[5 * scan_size // 8 : 7 * scan_size // 8]
            front_distance = self.minimum_valid_range(
                front_values, minimum_range, maximum_range
            )
            left_distance = self.minimum_valid_range(
                left_values, minimum_range, maximum_range
            )
            right_distance = self.minimum_valid_range(
                right_values, minimum_range, maximum_range
            )
            # Navigation control based on active FlightMode.
            if self.flight_mode == FlightMode.DISARMED:
                roll_disturbance = 0.0
                pitch_disturbance = 0.0
                yaw_disturbance = 0.0
            elif self.flight_mode == FlightMode.LANDING:
                roll_disturbance = 0.0
                pitch_disturbance = 0.0
                yaw_disturbance = 0.0
                dt = self.time_step / 1000.0
                self.landing_target_altitude = max(
                    0.0,
                    self.landing_target_altitude - self.LANDING_DESCENT_SPEED * dt,
                )
                if altitude <= self.GROUND_ALTITUDE_THRESHOLD:
                    print("Touchdown confirmed; disarming motors.")
                    self.flight_mode = FlightMode.DISARMED
            elif self.flight_mode == FlightMode.HOVER:
                roll_disturbance = 0.0
                pitch_disturbance = 0.0
                yaw_disturbance = 0.0
            elif self.flight_mode == FlightMode.MANUAL:
                # Safety timeout: zero out movement if heartbeat stops
                if self.getTime() - self.last_manual_cmd_time > self.MANUAL_TIMEOUT:
                    self.manual_roll = 0.0
                    self.manual_pitch = 0.0
                    self.manual_yaw = 0.0

                roll_disturbance = self.manual_roll
                pitch_disturbance = self.manual_pitch
                yaw_disturbance = self.manual_yaw

            elif self.flight_mode == FlightMode.RETURN_HOME:
                roll_disturbance = 0.0
                if distance_from_start <= self.HOME_TOLERANCE:
                    print("Arrived home; holding hover.")
                    self.flight_mode = FlightMode.HOVER
                    pitch_disturbance = 0.0
                    yaw_disturbance = 0.0
                elif front_distance < self.FRONT_CRITICAL_DISTANCE:
                    pitch_disturbance = 0.0
                    yaw_disturbance = self.MAX_YAW_DISTURBANCE
                else:
                    desired_yaw = math.atan2(
                        self.start_xy[1] - y_pos,
                        self.start_xy[0] - x_pos,
                    )
                    yaw_error = self.normalize_angle(desired_yaw - yaw)
                    yaw_disturbance = clamp(
                        0.8 * yaw_error,
                        -self.MAX_YAW_DISTURBANCE,
                        self.MAX_YAW_DISTURBANCE,
                    )
                    pitch_disturbance = -0.25 if abs(yaw_error) < 0.45 else 0.0
            elif self.flight_mode == FlightMode.AUTO:
                # Reset commands every simulation step.
                roll_disturbance = 0.0
                pitch_disturbance = 0.0
                yaw_disturbance = 0.0

                # Wait until the drone reaches operating altitude.
                if altitude <= self.target_altitude - 1.0:
                    pass

                # Turn away from an immediate obstacle.
                elif front_distance < self.FRONT_CRITICAL_DISTANCE:
                    pitch_disturbance = 0.0
                    yaw_disturbance = self.MAX_YAW_DISTURBANCE

                elif front_distance < self.FRONT_WARNING_DISTANCE:
                    pitch_disturbance = -.08
                    yaw_disturbance = 0.20

                # Both right-side alignment sensors can see the building.
                elif (
                    math.isfinite(front_right_distance)
                    and math.isfinite(rear_right_distance)
                ):

                    # The right wall is visible.
                    self.last_wall_seen_time = self.getTime()

                    average_right_distance = (
                        front_right_distance + rear_right_distance
                    ) / 2.0

                    wall_distance_error = (
                        self.TARGET_WALL_DISTANCE
                        - average_right_distance
                    )

                    if abs(wall_distance_error) < self.WALL_DISTANCE_DEADBAND:
                        wall_distance_error = 0.0

                    distance_yaw = clamp(
                        self.WALL_YAW_GAIN * wall_distance_error,
                        -0.15,
                        0.15,
                    )

                    # Combine parallel alignment with distance correction.
                    yaw_disturbance = clamp(
                        alignment_yaw + distance_yaw,
                        -self.MAX_YAW_DISTURBANCE,
                        self.MAX_YAW_DISTURBANCE,
                    )

                    # Do not move forward until parallel with the building.
                    if wall_aligned:
                        pitch_disturbance = self.WALL_FORWARD_COMMAND
                    else:
                        pitch_disturbance = 0.0

                else:
                    # The wall disappeared, which likely indicates an outside corner.
                    time_without_wall = (
                        self.getTime() - self.last_wall_seen_time
                    )

                    if time_without_wall < self.CORNER_ARC_TIME:
                        # Continue forward while turning around the corner.
                        pitch_disturbance = self.CORNER_FORWARD_COMMAND
                        yaw_disturbance = self.CORNER_YAW_COMMAND

                        print(
                            f"CORNER ARC: searching for wall, "
                            f"time={time_without_wall:.1f}s"
                        )
                    else:
                        # If the wall is still missing, stop and search in place.
                        pitch_disturbance = 0.0
                        yaw_disturbance = -0.12

                if self.getTime() - last_status_time >= 0.5:
                    print(
                        f"YOLOE detected={self.yoloe_detected} "
                        f"confidence={self.yoloe_confidence:.2f} "
                        f"coverage={self.yoloe_coverage:.2f}"
                    )
                    last_status_time = self.getTime()

                roll_disturbance, pitch_disturbance, yaw_disturbance = (
                    self.update_stuck_recovery(
                    x_pos,
                    y_pos,
                    altitude,
                    roll_disturbance,
                    pitch_disturbance,
                    yaw_disturbance,
                    )
                )

            if self.getTime() - last_ui_time >= 0.5:
                self.send_window_telemetry(
                    x_pos,
                    y_pos,
                    altitude,
                    yaw,
                    front_distance,
                    left_distance,
                    right_distance,
                )
                last_ui_time = self.getTime()

            # Flight stabilization & motor output.
            if self.flight_mode == FlightMode.DISARMED:
                self.front_left_motor.setVelocity(0.0)
                self.front_right_motor.setVelocity(0.0)
                self.rear_left_motor.setVelocity(0.0)
                self.rear_right_motor.setVelocity(0.0)
            else:
                roll_input = (
                    self.K_ROLL_P * clamp(roll, -1, 1)
                    + roll_acceleration
                    + roll_disturbance
                )
                pitch_input = (
                    self.K_PITCH_P * clamp(pitch, -1, 1)
                    + pitch_acceleration
                    + pitch_disturbance
                )
                yaw_input = yaw_disturbance
                active_target_altitude = (
                    self.landing_target_altitude
                    if self.flight_mode == FlightMode.LANDING
                    else self.target_altitude
                )
                altitude_error = (
                    active_target_altitude
                    - altitude
                    + self.K_VERTICAL_OFFSET
                )
                clamped_altitude_error = clamp(altitude_error, -1, 1)
                vertical_input = self.K_VERTICAL_P * pow(
                    clamped_altitude_error, 3.0
                )
                front_left_motor_input = (
                    self.K_VERTICAL_THRUST
                    + vertical_input
                    - yaw_input
                    + pitch_input
                    - roll_input
                )
                front_right_motor_input = (
                    self.K_VERTICAL_THRUST
                    + vertical_input
                    + yaw_input
                    + pitch_input
                    + roll_input
                )
                rear_left_motor_input = (
                    self.K_VERTICAL_THRUST
                    + vertical_input
                    + yaw_input
                    - pitch_input
                    - roll_input
                )
                rear_right_motor_input = (
                    self.K_VERTICAL_THRUST
                    + vertical_input
                    - yaw_input
                    - pitch_input
                    + roll_input
                )
                self.front_left_motor.setVelocity(front_left_motor_input)
                self.front_right_motor.setVelocity(-front_right_motor_input)
                self.rear_left_motor.setVelocity(-rear_left_motor_input)
                self.rear_right_motor.setVelocity(rear_right_motor_input)


robot = Mavic()
robot.run()
