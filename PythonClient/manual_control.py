#!/usr/bin/env python3

# Copyright (c) 2017 Computer Vision Center (CVC) at the Universitat Autonoma de
# Barcelona (UAB).
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

# Keyboard controlling for CARLA. Please refer to client_example.py for a simpler
# and more documented example.

"""
Welcome to CARLA manual control.

Use ARROWS or WASD keys for control.

    W            : throttle
    S            : brake
    AD           : steer
    Q            : toggle reverse
    Space        : hand-brake
    P            : toggle autopilot

    R            : restart level

Xbox controller:
    Left stick    : steer
    RT / LT       : throttle / brake
    A             : hand-brake
    B             : toggle reverse
    Y             : toggle autopilot
    Menu/Start    : restart level

Camera rendering is disabled by default to reduce CPU/GPU usage.
Use --camera-render to draw the camera feeds in the PyGame window.
Manual speed is limited to 80 km/h by default.
The speed limiter eases off throttle before the limit and brakes gently.
    Waypoints are saved to waypoints.csv by default.

STARTING in a moment...
"""

from __future__ import print_function

import os
import argparse
import csv
import logging
import random
import time

# Must be set before importing the legacy CARLA protobuf modules.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

try:
    import pygame
    from pygame.locals import K_DOWN
    from pygame.locals import K_LEFT
    from pygame.locals import K_RIGHT
    from pygame.locals import K_SPACE
    from pygame.locals import K_UP
    from pygame.locals import K_a
    from pygame.locals import K_d
    from pygame.locals import K_p
    from pygame.locals import K_q
    from pygame.locals import K_r
    from pygame.locals import K_s
    from pygame.locals import K_w
except ImportError:
    raise RuntimeError('cannot import pygame, make sure pygame package is installed')

try:
    import numpy as np
except ImportError:
    raise RuntimeError('cannot import numpy, make sure numpy package is installed')

from carla import image_converter
from carla import sensor
from carla.client import make_carla_client, VehicleControl
from carla.planner.map import CarlaMap
from carla.settings import CarlaSettings
from carla.tcp import TCPConnectionError
from carla.util import print_over_same_line


WINDOW_WIDTH = 320
WINDOW_HEIGHT = 180
MINI_WINDOW_WIDTH = 320/2
MINI_WINDOW_HEIGHT = 180/2


def make_carla_settings(args):
    """Make a CarlaSettings object with the settings we need."""
    settings = CarlaSettings()
    settings.set(
        SynchronousMode=False,
        SendNonPlayerAgentsInfo=True,
        NumberOfVehicles=0,
        NumberOfPedestrians=0,
        WeatherId=random.choice([1, 3, 7, 8, 14]),
        QualityLevel=args.quality_level)
    settings.randomize_seeds()
    if not args.no_camera_render:
        camera0 = sensor.Camera('CameraRGB')
        camera0.set_image_size(WINDOW_WIDTH, WINDOW_HEIGHT)
        camera0.set_position(2.0, 0.0, 1.4)
        camera0.set_rotation(0.0, 0.0, 0.0)
        settings.add_sensor(camera0)
        camera1 = sensor.Camera('CameraDepth', PostProcessing='Depth')
        camera1.set_image_size(MINI_WINDOW_WIDTH, MINI_WINDOW_HEIGHT)
        camera1.set_position(2.0, 0.0, 1.4)
        camera1.set_rotation(0.0, 0.0, 0.0)
        settings.add_sensor(camera1)
        camera2 = sensor.Camera('CameraSemSeg', PostProcessing='SemanticSegmentation')
        camera2.set_image_size(MINI_WINDOW_WIDTH, MINI_WINDOW_HEIGHT)
        camera2.set_position(2.0, 0.0, 1.4)
        camera2.set_rotation(0.0, 0.0, 0.0)
        settings.add_sensor(camera2)
    if args.lidar:
        lidar = sensor.Lidar('Lidar32')
        lidar.set_position(0, 0, 2.5)
        lidar.set_rotation(0, 0, 0)
        lidar.set(
            Channels=32,
            Range=50,
            PointsPerSecond=100000,
            RotationFrequency=10,
            UpperFovLimit=10,
            LowerFovLimit=-30)
        settings.add_sensor(lidar)
    return settings


class Timer(object):
    def __init__(self):
        self.step = 0
        self._lap_step = 0
        self._lap_time = time.time()

    def tick(self):
        self.step += 1

    def lap(self):
        self._lap_step = self.step
        self._lap_time = time.time()

    def ticks_per_second(self):
        return float(self.step - self._lap_step) / self.elapsed_seconds_since_lap()

    def elapsed_seconds_since_lap(self):
        return time.time() - self._lap_time


class CarlaGame(object):
    def __init__(self, carla_client, args):
        self.client = carla_client
        self._carla_settings = make_carla_settings(args)
        self._timer = None
        self._display = None
        self._main_image = None
        self._mini_view_image1 = None
        self._mini_view_image2 = None
        self._enable_autopilot = args.autopilot
        self._lidar_measurement = None
        self._map_view = None
        self._is_on_reverse = False
        self._display_map = args.map
        self._render_cameras = not args.no_camera_render
        self._max_speed_kmh = args.max_speed_kmh
        self._speed_limit_soft_zone_kmh = args.speed_limit_soft_zone_kmh
        self._speed_limit_brake_gain = args.speed_limit_brake_gain
        self._gamepad_enabled = not args.no_gamepad
        self._gamepad_index = args.gamepad_index
        self._gamepad_deadzone = args.gamepad_deadzone
        self._gamepad_steer_exponent = args.gamepad_steer_exponent
        self._gamepad_steer_axis = args.gamepad_steer_axis
        self._gamepad_throttle_axis = args.gamepad_throttle_axis
        self._gamepad_brake_axis = args.gamepad_brake_axis
        self._gamepad_hand_brake_button = args.gamepad_hand_brake_button
        self._gamepad_reverse_button = args.gamepad_reverse_button
        self._gamepad_autopilot_button = args.gamepad_autopilot_button
        self._gamepad_restart_button = args.gamepad_restart_button
        self._gamepad = None
        self._gamepad_previous_buttons = {}
        self._gamepad_throttle_rest = -1.0
        self._gamepad_brake_rest = -1.0
        self._city_name = None
        self._map = None
        self._map_shape = None
        self._map_view = None
        self._position = None
        self._agent_positions = None
        self._waypoints_csv_path = args.waypoints_csv
        self._waypoint_save_interval = args.waypoint_save_interval
        self._waypoints_file = None
        self._waypoints_writer = None
        self._last_waypoint_save_time = 0.0

    def execute(self):
        """Launch the PyGame."""
        pygame.init()
        try:
            self._initialize_game()
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                self._on_loop()
                self._on_render()
        finally:
            self._close_waypoints_csv()
            pygame.quit()

    def _initialize_game(self):
        self._initialize_waypoints_csv()
        self._on_new_episode()

        if self._city_name is not None:
            self._map = CarlaMap(self._city_name, 0.1643, 50.0)
            self._map_shape = self._map.map_image.shape
            self._map_view = self._map.get_map(WINDOW_HEIGHT)

            extra_width = int((WINDOW_HEIGHT/float(self._map_shape[0]))*self._map_shape[1])
            self._display = pygame.display.set_mode(
                (WINDOW_WIDTH + extra_width, WINDOW_HEIGHT),
                pygame.HWSURFACE | pygame.DOUBLEBUF)
        else:
            self._display = pygame.display.set_mode(
                (WINDOW_WIDTH, WINDOW_HEIGHT),
                pygame.HWSURFACE | pygame.DOUBLEBUF)

        logging.debug('pygame started')
        self._initialize_gamepad()

    def _initialize_gamepad(self):
        if not self._gamepad_enabled:
            return

        pygame.joystick.init()
        gamepad_count = pygame.joystick.get_count()
        if gamepad_count == 0:
            logging.warning('no gamepad detected; keyboard control remains active')
            return
        if self._gamepad_index >= gamepad_count:
            logging.warning(
                'gamepad index %d unavailable; detected %d gamepad(s)',
                self._gamepad_index,
                gamepad_count)
            return

        self._gamepad = pygame.joystick.Joystick(self._gamepad_index)
        self._gamepad.init()
        self._gamepad_throttle_rest = self._get_gamepad_axis(
            self._gamepad_throttle_axis)
        self._gamepad_brake_rest = self._get_gamepad_axis(
            self._gamepad_brake_axis)
        logging.info(
            'using gamepad %d: %s (%d axes, %d buttons)',
            self._gamepad_index,
            self._gamepad.get_name(),
            self._gamepad.get_numaxes(),
            self._gamepad.get_numbuttons())

    def _initialize_waypoints_csv(self):
        if not self._waypoints_csv_path:
            return
        self._waypoints_file = open(self._waypoints_csv_path, 'w', newline='')
        self._waypoints_writer = csv.writer(self._waypoints_file)
        self._waypoints_writer.writerow(['x', 'y', 'yaw', 'speed_kmh'])
        self._waypoints_file.flush()
        logging.info('saving waypoints to %s', self._waypoints_csv_path)

    def _close_waypoints_csv(self):
        if self._waypoints_file is not None:
            self._waypoints_file.close()
            self._waypoints_file = None
            self._waypoints_writer = None

    def _on_new_episode(self):
        self._carla_settings.randomize_seeds()
        self._carla_settings.randomize_weather()
        scene = self.client.load_settings(self._carla_settings)
        if self._display_map:
            self._city_name = scene.map_name
        number_of_player_starts = len(scene.player_start_spots)
        player_start = np.random.randint(number_of_player_starts)
        print('Starting new episode...')
        self.client.start_episode(player_start)
        self._timer = Timer()
        self._is_on_reverse = False
        self._last_waypoint_save_time = 0.0

    def _on_loop(self):
        self._timer.tick()

        measurements, sensor_data = self.client.read_data()

        self._main_image = sensor_data.get('CameraRGB', None)
        self._mini_view_image1 = sensor_data.get('CameraDepth', None)
        self._mini_view_image2 = sensor_data.get('CameraSemSeg', None)
        self._lidar_measurement = sensor_data.get('Lidar32', None)

        self._save_waypoint(measurements.player_measurements)

        # Print measurements every second.
        if self._timer.elapsed_seconds_since_lap() > 1.0:
            if self._city_name is not None:
                # Function to get car position on map.
                map_position = self._map.convert_to_pixel([
                    measurements.player_measurements.transform.location.x,
                    measurements.player_measurements.transform.location.y,
                    measurements.player_measurements.transform.location.z])
                # Function to get orientation of the road car is in.
                lane_orientation = self._map.get_lane_orientation([
                    measurements.player_measurements.transform.location.x,
                    measurements.player_measurements.transform.location.y,
                    measurements.player_measurements.transform.location.z])

                self._print_player_measurements_map(
                    measurements.player_measurements,
                    map_position,
                    lane_orientation)
            else:
                self._print_player_measurements(measurements.player_measurements)

            # Plot position on the map as well.

            self._timer.lap()

        control = self._get_manual_control(pygame.key.get_pressed())
        # Set the player position
        if self._city_name is not None:
            self._position = self._map.convert_to_pixel([
                measurements.player_measurements.transform.location.x,
                measurements.player_measurements.transform.location.y,
                measurements.player_measurements.transform.location.z])
            self._agent_positions = measurements.non_player_agents

        if control is None:
            self._on_new_episode()
        elif self._enable_autopilot:
            self.client.send_control(measurements.player_measurements.autopilot_control)
        else:
            self._apply_manual_speed_limit(control, measurements.player_measurements)
            self.client.send_control(control)

    def _save_waypoint(self, player_measurements):
        if self._waypoints_writer is None:
            return
        current_time = time.time()
        if (self._waypoint_save_interval > 0.0 and
                current_time - self._last_waypoint_save_time <
                self._waypoint_save_interval):
            return
        transform = player_measurements.transform
        self._waypoints_writer.writerow([
            '{:.6f}'.format(transform.location.x),
            '{:.6f}'.format(transform.location.y),
            '{:.6f}'.format(transform.rotation.yaw),
            '{:.6f}'.format(player_measurements.forward_speed * 3.6)])
        self._waypoints_file.flush()
        self._last_waypoint_save_time = current_time

    def _get_manual_control(self, keys):
        control = self._get_keyboard_control(keys)
        if control is None:
            return None

        if self._apply_gamepad_control(control) is None:
            return None

        return control

    def _get_keyboard_control(self, keys):
        """
        Return a VehicleControl message based on the pressed keys. Return None
        if a new episode was requested.
        """
        if keys[K_r]:
            return None
        control = VehicleControl()
        if keys[K_LEFT] or keys[K_a]:
            control.steer = -1.0
        if keys[K_RIGHT] or keys[K_d]:
            control.steer = 1.0
        if keys[K_UP] or keys[K_w]:
            control.throttle = 1.0
        if keys[K_DOWN] or keys[K_s]:
            control.brake = 1.0
        if keys[K_SPACE]:
            control.hand_brake = True
        if keys[K_q]:
            self._is_on_reverse = not self._is_on_reverse
        if keys[K_p]:
            self._enable_autopilot = not self._enable_autopilot
        control.reverse = self._is_on_reverse
        return control

    def _apply_gamepad_control(self, control):
        if self._gamepad is None:
            return control

        if self._gamepad_button_pressed_once(self._gamepad_restart_button):
            return None
        if self._gamepad_button_pressed_once(self._gamepad_reverse_button):
            self._is_on_reverse = not self._is_on_reverse
        if self._gamepad_button_pressed_once(self._gamepad_autopilot_button):
            self._enable_autopilot = not self._enable_autopilot

        steer = self._shape_gamepad_steer(
            self._get_gamepad_axis(self._gamepad_steer_axis))
        throttle = self._get_gamepad_trigger(
            self._gamepad_throttle_axis,
            self._gamepad_throttle_rest)
        brake = self._get_gamepad_trigger(
            self._gamepad_brake_axis,
            self._gamepad_brake_rest)

        if abs(steer) > 0.0:
            control.steer = steer
        if throttle > 0.0:
            control.throttle = throttle
        if brake > 0.0:
            control.brake = brake
        if self._gamepad_button_pressed(self._gamepad_hand_brake_button):
            control.hand_brake = True
        control.reverse = self._is_on_reverse
        return control

    def _get_gamepad_axis(self, axis):
        if self._gamepad is None or axis < 0 or axis >= self._gamepad.get_numaxes():
            return 0.0
        return self._gamepad.get_axis(axis)

    def _get_gamepad_trigger(self, axis, rest_value):
        value = self._get_gamepad_axis(axis)
        if rest_value > 0.5:
            value = 0.5 * (1.0 - value)
        elif rest_value < -0.5:
            value = 0.5 * (value + 1.0)
        value = max(0.0, min(1.0, value))
        if value < self._gamepad_deadzone:
            return 0.0
        return value

    def _apply_gamepad_deadzone(self, value):
        if abs(value) < self._gamepad_deadzone:
            return 0.0
        return value

    def _shape_gamepad_steer(self, value):
        value = self._apply_gamepad_deadzone(value)
        if value == 0.0:
            return 0.0
        sign = -1.0 if value < 0.0 else 1.0
        shaped = abs(value) ** self._gamepad_steer_exponent
        return sign * min(1.0, shaped)

    def _gamepad_button_pressed(self, button):
        if self._gamepad is None or button < 0 or button >= self._gamepad.get_numbuttons():
            return False
        return bool(self._gamepad.get_button(button))

    def _gamepad_button_pressed_once(self, button):
        pressed = self._gamepad_button_pressed(button)
        was_pressed = self._gamepad_previous_buttons.get(button, False)
        self._gamepad_previous_buttons[button] = pressed
        return pressed and not was_pressed

    def _apply_manual_speed_limit(self, control, player_measurements):
        if self._max_speed_kmh <= 0.0:
            return

        speed_kmh = abs(player_measurements.forward_speed * 3.6)
        soft_zone_kmh = min(
            max(0.1, self._speed_limit_soft_zone_kmh),
            self._max_speed_kmh)
        soft_start_kmh = self._max_speed_kmh - soft_zone_kmh
        if speed_kmh < soft_start_kmh:
            return

        if speed_kmh <= self._max_speed_kmh:
            proximity = (speed_kmh - soft_start_kmh) / soft_zone_kmh
            max_throttle = max(0.0, 1.0 - proximity * proximity)
            control.throttle = min(control.throttle, max_throttle)
            return

        overspeed = speed_kmh - self._max_speed_kmh
        control.throttle = 0.0
        if overspeed > 1.0 and control.brake <= 0.0:
            brake_gain = max(0.0, self._speed_limit_brake_gain)
            control.brake = min(0.35, brake_gain * overspeed)

    def _print_player_measurements_map(
            self,
            player_measurements,
            map_position,
            lane_orientation):
        message = 'Step {step} ({fps:.1f} FPS): '
        message += 'Map Position ({map_x:.1f},{map_y:.1f}) '
        message += 'Lane Orientation ({ori_x:.1f},{ori_y:.1f}) '
        message += '{speed:.2f} km/h, '
        message += '{other_lane:.0f}% other lane, {offroad:.0f}% off-road'
        message = message.format(
            map_x=map_position[0],
            map_y=map_position[1],
            ori_x=lane_orientation[0],
            ori_y=lane_orientation[1],
            step=self._timer.step,
            fps=self._timer.ticks_per_second(),
            speed=player_measurements.forward_speed * 3.6,
            other_lane=100 * player_measurements.intersection_otherlane,
            offroad=100 * player_measurements.intersection_offroad)
        print_over_same_line(message)

    def _print_player_measurements(self, player_measurements):
        message = 'Step {step} ({fps:.1f} FPS): '
        message += '{speed:.2f} km/h, '
        message += '{other_lane:.0f}% other lane, {offroad:.0f}% off-road'
        message = message.format(
            step=self._timer.step,
            fps=self._timer.ticks_per_second(),
            speed=player_measurements.forward_speed * 3.6,
            other_lane=100 * player_measurements.intersection_otherlane,
            offroad=100 * player_measurements.intersection_offroad)
        print_over_same_line(message)

    def _on_render(self):
        gap_x = (WINDOW_WIDTH - 2 * MINI_WINDOW_WIDTH) / 3
        mini_image_y = WINDOW_HEIGHT - MINI_WINDOW_HEIGHT - gap_x

        if not self._render_cameras:
            self._display.fill((0, 0, 0))

        if self._render_cameras and self._main_image is not None:
            array = image_converter.to_rgb_array(self._main_image)
            surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))
            self._display.blit(surface, (0, 0))

        if self._render_cameras and self._mini_view_image1 is not None:
            array = image_converter.depth_to_logarithmic_grayscale(self._mini_view_image1)
            surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))
            self._display.blit(surface, (gap_x, mini_image_y))

        if self._render_cameras and self._mini_view_image2 is not None:
            array = image_converter.labels_to_cityscapes_palette(
                self._mini_view_image2)
            surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))

            self._display.blit(
                surface, (2 * gap_x + MINI_WINDOW_WIDTH, mini_image_y))

        if self._lidar_measurement is not None:
            lidar_data = np.array(self._lidar_measurement.data[:, :2])
            lidar_data *= 2.0
            lidar_data += 100.0
            lidar_data = np.fabs(lidar_data)
            lidar_data = lidar_data.astype(np.int32)
            lidar_data = np.reshape(lidar_data, (-1, 2))
            #draw lidar
            lidar_img_size = (200, 200, 3)
            lidar_img = np.zeros(lidar_img_size)
            lidar_img[tuple(lidar_data.T)] = (255, 255, 255)
            surface = pygame.surfarray.make_surface(lidar_img)
            self._display.blit(surface, (10, 10))

        if self._map_view is not None:
            array = self._map_view
            array = array[:, :, :3]

            new_window_width = \
                (float(WINDOW_HEIGHT) / float(self._map_shape[0])) * \
                float(self._map_shape[1])
            surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))

            w_pos = int(self._position[0]*(float(WINDOW_HEIGHT)/float(self._map_shape[0])))
            h_pos = int(self._position[1] *(new_window_width/float(self._map_shape[1])))

            pygame.draw.circle(surface, [255, 0, 0, 255], (w_pos, h_pos), 6, 0)
            for agent in self._agent_positions:
                if agent.HasField('vehicle'):
                    agent_position = self._map.convert_to_pixel([
                        agent.vehicle.transform.location.x,
                        agent.vehicle.transform.location.y,
                        agent.vehicle.transform.location.z])

                    w_pos = int(agent_position[0]*(float(WINDOW_HEIGHT)/float(self._map_shape[0])))
                    h_pos = int(agent_position[1] *(new_window_width/float(self._map_shape[1])))

                    pygame.draw.circle(surface, [255, 0, 255, 255], (w_pos, h_pos), 4, 0)

            self._display.blit(surface, (WINDOW_WIDTH, 0))

        pygame.display.flip()


def main():
    argparser = argparse.ArgumentParser(
        description='CARLA Manual Control Client')
    argparser.add_argument(
        '-v', '--verbose',
        action='store_true',
        dest='debug',
        help='print debug information')
    argparser.add_argument(
        '--host',
        metavar='H',
        default='localhost',
        help='IP of the host server (default: localhost)')
    argparser.add_argument(
        '-p', '--port',
        metavar='P',
        default=2000,
        type=int,
        help='TCP port to listen to (default: 2000)')
    argparser.add_argument(
        '-a', '--autopilot',
        action='store_true',
        help='enable autopilot')
    argparser.add_argument(
        '-l', '--lidar',
        action='store_true',
        help='enable Lidar')
    argparser.add_argument(
        '-q', '--quality-level',
        choices=['Low', 'Epic'],
        type=lambda s: s.title(),
        default='Low',
        help='graphics quality level, a lower level makes the simulation run considerably faster')
    argparser.add_argument(
        '-m', '--map',
        action='store_true',
        help='plot the map of the current city')
    argparser.add_argument(
        '--no-camera-render',
        action='store_true',
        default=True,
        help='keep the PyGame window open but do not render camera images (default)')
    argparser.add_argument(
        '--camera-render',
        action='store_false',
        dest='no_camera_render',
        help='render camera images in the PyGame window')
    argparser.add_argument(
        '--max-speed-kmh',
        default=80.0,
        type=float,
        help='maximum manual-control speed in km/h; use 0 to disable (default: 80)')
    argparser.add_argument(
        '--speed-limit-soft-zone-kmh',
        default=60.0,
        type=float,
        help='km/h before max speed where throttle is eased off (default: 8)')
    argparser.add_argument(
        '--speed-limit-brake-gain',
        default=0.025,
        type=float,
        help='brake strength per km/h above max speed (default: 0.025)')
    argparser.add_argument(
        '--no-gamepad',
        action='store_true',
        help='disable pygame joystick/gamepad control')
    argparser.add_argument(
        '--gamepad-index',
        default=0,
        type=int,
        help='pygame joystick index to use (default: 0)')
    argparser.add_argument(
        '--gamepad-deadzone',
        default=0.12,
        type=float,
        help='left-stick deadzone for steering (default: 0.12)')
    argparser.add_argument(
        '--gamepad-steer-exponent',
        default=3.0,
        type=float,
        help='steering response exponent; higher is softer near center (default: 3.0)')
    argparser.add_argument(
        '--gamepad-steer-axis',
        default=0,
        type=int,
        help='steering axis, usually left stick X on Xbox controllers (default: 0)')
    argparser.add_argument(
        '--gamepad-throttle-axis',
        default=5,
        type=int,
        help='throttle axis, usually RT on Xbox controllers (default: 4)')
    argparser.add_argument(
        '--gamepad-brake-axis',
        default=4,
        type=int,
        help='brake axis, usually LT on Xbox controllers (default: 5)')
    argparser.add_argument(
        '--gamepad-hand-brake-button',
        default=0,
        type=int,
        help='hand-brake button, usually A on Xbox controllers (default: 0)')
    argparser.add_argument(
        '--gamepad-reverse-button',
        default=1,
        type=int,
        help='reverse toggle button, usually B on Xbox controllers (default: 1)')
    argparser.add_argument(
        '--gamepad-autopilot-button',
        default=3,
        type=int,
        help='autopilot toggle button, usually Y on Xbox controllers (default: 3)')
    argparser.add_argument(
        '--gamepad-restart-button',
        default=7,
        type=int,
        help='restart button, usually Menu/Start on Xbox controllers (default: 7)')
    argparser.add_argument(
        '--waypoints-csv',
        default='./waypoints.csv',
        help='CSV file where the driven waypoints are saved (default: waypoints.csv; empty disables saving)')
    argparser.add_argument(
        '--waypoint-save-interval',
        default=0.2,
        type=float,
        help='seconds between saved waypoints; use 0 to save every frame (default: 0.5)')
    args = argparser.parse_args()

    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(format='%(levelname)s: %(message)s', level=log_level)

    logging.info('listening to server %s:%s', args.host, args.port)

    print(__doc__)

    while True:
        try:

            with make_carla_client(args.host, args.port) as client:
                game = CarlaGame(client, args)
                game.execute()
                break

        except TCPConnectionError as error:
            logging.error(error)
            time.sleep(1)


if __name__ == '__main__':

    try:
        main()
    except KeyboardInterrupt:
        print('\nCancelled by user. Bye!')
