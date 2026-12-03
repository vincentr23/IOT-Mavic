"""inspection_drone controller."""

from controller import Robot
import math
import os

import sys 
try:
    import numpy as np
except ImportError:
    sys.exit("Warning: 'numpy' module not found.")

CLOCKWISE = 1
COUNTER_CLOCKWISE = -1

def clamp(value, value_min, value_max):
    return min(max(value, value_min), value_max)


class Mavic (Robot):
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

    FRONT_WARNING_DISTANCE = 2.5
    FRONT_CRITICAL_DISTANCE = 1.5

    # YOLOE performs zero-shot building segmentation from text prompts. It is
    # intentionally kept outside the flight-control decisions: LiDAR remains
    # responsible for collision avoidance and navigation.
    YOLOE_ENABLED = True
    YOLOE_MODEL = "yoloe-26s-seg.pt"
    YOLOE_PROMPTS = ["building", "building facade", "exterior wall"]
    YOLOE_CONFIDENCE = 0.20
    YOLOE_IMAGE_SIZE = 640
    YOLOE_UPDATE_INTERVAL = 1.0
    SAVE_YOLOE_PREVIEWS = True
    YOLOE_PREVIEW_INTERVAL = 2.0
    # Precision between the target position and the robot position in meters
    target_precision = 0.5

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
        motors = [self.front_left_motor, self.front_right_motor,
                  self.rear_left_motor, self.rear_right_motor]
        for motor in motors:
            motor.setPosition(float('inf'))
            motor.setVelocity(1)

        self.current_pose = 6 * [0]  # X, Y, Z, yaw, pitch, roll
        self.target_position = [0, 0, 0]
        self.target_index = 0
        self.target_altitude = 0

        self.avoidance_state = "NORMAL"
        self.avoidance_direction = CLOCKWISE
        self.avoidance_yaw = 0.0
        self.bypass_start_position = None

        self.filtered_right_distance = None

        # YOLOE initialization. Failure does not stop the flight controller;
        # the drone continues using its existing LiDAR behavior.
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

    def update_yoloe(self):
        """Run zero-shot building segmentation at a limited update rate."""
        if self.yoloe_model is None:
            return

        if (
            self.getTime() - self.last_yoloe_time
            < self.YOLOE_UPDATE_INTERVAL
        ):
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

            if (
                result.boxes is None
                or len(result.boxes) == 0
            ):
                self.yoloe_detected = False
                self.yoloe_confidence = 0.0
                self.yoloe_coverage = 0.0
                return

            confidences = result.boxes.conf.cpu().numpy()
            self.yoloe_confidence = float(np.max(confidences))
            self.yoloe_detected = (
                self.yoloe_confidence >= self.YOLOE_CONFIDENCE
            )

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
                    import cv2

                    preview = result.plot()
                    filename = os.path.join(
                        self.yoloe_preview_directory,
                        f"detection_{self.yoloe_preview_number:05d}.jpg",
                    )
                    #cv2.imwrite(filename, preview)
                    self.yoloe_preview_number += 1
                    self.last_yoloe_preview_time = self.getTime()
                    print(f"YOLOE preview saved: {filename}")
                except Exception as preview_error:
                    print(f"WARNING: YOLOE preview not saved: {preview_error}")
                    self.SAVE_YOLOE_PREVIEWS = False

        except Exception as error:
            # Disable repeated inference attempts rather than disrupting the
            # high-frequency stabilization loop.
            print(f"WARNING: YOLOE inference disabled: {error}")
            self.yoloe_model = None
            self.yoloe_detected = False
            self.yoloe_confidence = 0.0
            self.yoloe_coverage = 0.0

    def set_position(self, pos):
        """
        Set the new absolute position of the robot
        Parameters:
            pos (list): [X,Y,Z,yaw,pitch,roll] current absolute position and angles
        """
        self.current_pose = pos

    def move_to_target(self, waypoints, verbose_movement=False, verbose_target=False):
        """
        Move the robot to the given coordinates
        Parameters:
            waypoints (list): list of X,Y coordinates
            verbose_movement (bool): whether to print remaning angle and distance or not
            verbose_target (bool): whether to print targets or not
        Returns:
            yaw_disturbance (float): yaw disturbance (negative value to go on the right)
            pitch_disturbance (float): pitch disturbance (negative value to go forward)
        """

        if self.target_position[0:2] == [0, 0]:  # Initialization
            self.target_position[0:2] = waypoints[0]
            if verbose_target:
                print("First target: ", self.target_position[0:2])

        # if the robot is at the position with a precision of target_precision
        if all([abs(x1 - x2) < self.target_precision for (x1, x2) in zip(self.target_position, self.current_pose[0:2])]):

            self.target_index += 1
            if self.target_index > len(waypoints) - 1:
                self.target_index = 0
            self.target_position[0:2] = waypoints[self.target_index]
            if verbose_target:
                print("Target reached! New target: ",
                      self.target_position[0:2])

        # This will be in ]-pi;pi]
        self.target_position[2] = np.arctan2(
            self.target_position[1] - self.current_pose[1], self.target_position[0] - self.current_pose[0])
        # This is now in ]-2pi;2pi[
        angle_left = self.target_position[2] - self.current_pose[5]
        # Normalize turn angle to ]-pi;pi]
        angle_left = (angle_left + 2 * np.pi) % (2 * np.pi)
        if (angle_left > np.pi):
            angle_left -= 2 * np.pi

        # Turn the robot to the left or to the right according the value and the sign of angle_left
        yaw_disturbance = self.MAX_YAW_DISTURBANCE * angle_left / (2 * np.pi)
        # non proportional and decreasing function
        pitch_disturbance = clamp(
            np.log10(abs(angle_left)), self.MAX_PITCH_DISTURBANCE, 0.1)

        if verbose_movement:
            distance_left = np.sqrt(((self.target_position[0] - self.current_pose[0]) ** 2) + (
                (self.target_position[1] - self.current_pose[1]) ** 2))
            print("remaning angle: {:.4f}, remaning distance: {:.4f}".format(
                angle_left, distance_left))
        return yaw_disturbance, pitch_disturbance

    def minimum_valid_range(self, values, minimum, maximum):
        valid = [
            value for value in values
            if math.isfinite(value)
            and minimum <= value <= maximum
        ]

        return min(valid) if valid else float("inf")


    def normalize_angle(self, angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi

        while angle < -math.pi:
            angle += 2.0 * math.pi

        return angle

    def run(self):
        t1 = self.getTime()

        roll_disturbance = 0.0
        pitch_disturbance = 0.0
        yaw_disturbance = 0.0

        # Start with short, nearby waypoints.
        waypoints = [
            [-45, 5],
            [-55, 5],
            [-55, 15],
            [-45, 15]
        ]

        self.target_altitude = 2.0

        last_status_time = -1.0

        while self.step(self.time_step) != -1:

            # Read flight sensors.
            roll, pitch, yaw = self.imu.getRollPitchYaw()
            x_pos, y_pos, altitude = self.gps.getValues()

            # Record the initial XY position once.
            if self.start_xy is None:
                self.start_xy = [x_pos, y_pos]

                print(
                    f"Starting XY recorded: "
                    f"({x_pos:.2f}, {y_pos:.2f})"
                )

            distance_from_start = math.hypot(
                x_pos - self.start_xy[0],
                y_pos - self.start_xy[1],
            )

            # Arm the lap detector after the drone leaves the starting area.
            if (
                distance_from_start
                >= self.START_ZONE_EXIT_RADIUS
            ):
                self.has_left_start_zone = True

            # Increase altitude when the drone returns after leaving.
            elif (
                distance_from_start
                <= self.START_ZONE_RADIUS
                and self.has_left_start_zone
            ):
                previous_altitude = self.target_altitude

                self.target_altitude = min(
                    self.target_altitude
                    + self.ALTITUDE_STEP,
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

            roll_acceleration, pitch_acceleration, _ = (
                self.gyro.getValues()
            )

            self.set_position([
                x_pos,
                y_pos,
                altitude,
                roll,
                pitch,
                yaw
            ])

            # YOLOE runs independently from navigation and at a much lower
            # rate than the stabilization loop.
            self.update_yoloe()

            # Read LiDAR.
            ranges = self.lidar.getRangeImage()
            scan_size = len(ranges)

            minimum_range = self.lidar.getMinRange()
            maximum_range = self.lidar.getMaxRange()

            # For a cylindrical 360-degree Webots LiDAR, the middle
            # of the range image should face forward.
            front_center = scan_size // 2
            front_half_width = scan_size // 12  # 30 degrees each side

            front_values = ranges[
                front_center - front_half_width:
                front_center + front_half_width
            ]

            # Approximate 90-degree sectors on either side.
            left_values = ranges[
                scan_size // 8:
                3 * scan_size // 8
            ]

            right_values = ranges[
                5 * scan_size // 8:
                7 * scan_size // 8
            ]

            front_distance = self.minimum_valid_range(
                front_values,
                minimum_range,
                maximum_range
            )

            left_distance = self.minimum_valid_range(
                left_values,
                minimum_range,
                maximum_range
            )

            right_distance = self.minimum_valid_range(
                right_values,
                minimum_range,
                maximum_range
            )

            WARNING_DISTANCE = 3.5
            BYPASS_DISTANCE = 3.0

            if altitude > self.target_altitude - 1.0:

                # Emergency protection: stop and turn left.
                if front_distance < self.FRONT_CRITICAL_DISTANCE:
                    pitch_disturbance = 0.0
                    yaw_disturbance = self.MAX_YAW_DISTURBANCE

                    print(
                        f"Critical obstacle ahead: "
                        f"{front_distance:.2f} m"
                    )

                # Begin turning before reaching the wall ahead.
                elif front_distance < self.FRONT_WARNING_DISTANCE:
                    pitch_disturbance = -0.10
                    yaw_disturbance = 0.30

                # The right-side wall is visible.
                elif math.isfinite(right_distance):
                    wall_error = (
                        self.TARGET_WALL_DISTANCE
                        - right_distance
                    )

                    # Prevent small measurement changes from causing oscillation.
                    if abs(wall_error) < self.WALL_DISTANCE_DEADBAND:
                        wall_error = 0.0

                    yaw_disturbance = clamp(
                        self.WALL_YAW_GAIN * wall_error,
                        -0.25,
                        0.25
                    )

                    pitch_disturbance = self.WALL_FORWARD_COMMAND

                # The right wall disappeared, likely at an outside corner.
                else:
                    pitch_disturbance = -0.15

                    # Search toward the right for the wall.
                    yaw_disturbance = -0.15

            if self.getTime() - last_status_time >= 0.5:
                print(
                    f"YOLOE detected={self.yoloe_detected} "
                    f"confidence={self.yoloe_confidence:.2f} "
                    f"coverage={self.yoloe_coverage:.2f}"
                )
                last_status_time = self.getTime()

            # Flight stabilization.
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

            altitude_error = (
                self.target_altitude
                - altitude
                + self.K_VERTICAL_OFFSET
            )

            clamped_altitude_error = clamp(
                altitude_error,
                -1,
                1
            )

            vertical_input = (
                self.K_VERTICAL_P
                * pow(clamped_altitude_error, 3.0)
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

            self.front_left_motor.setVelocity(
                front_left_motor_input
            )

            self.front_right_motor.setVelocity(
                -front_right_motor_input
            )

            self.rear_left_motor.setVelocity(
                -rear_left_motor_input
            )

            self.rear_right_motor.setVelocity(
                rear_right_motor_input
            )

# To use this controller, the basicTimeStep should be set to 8 and the defaultDamping
# with a linear and angular damping both of 0.5
robot = Mavic()
robot.run()
