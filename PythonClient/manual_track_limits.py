#!/usr/bin/env python3

"""Manual CARLA control for recording one track-limit lap per side.

Use ARROWS or WASD keys for control.

    W            : throttle
    S            : brake
    AD           : steer
    Q            : toggle reverse
    Space        : hand-brake
    P            : toggle autopilot
    R            : restart level

Track-limit recording:

    1            : select left limit
    2            : select right limit
    G            : start/stop recording the selected side
    H            : print this help

The output CSV contains only: x,y,side.
Recording a side again replaces the previous lap for that side and keeps the
other side.
"""

from __future__ import print_function

import argparse
import csv
import logging
import os
import random
import time

try:
    import pygame
    from pygame.locals import K_1
    from pygame.locals import K_2
    from pygame.locals import K_DOWN
    from pygame.locals import K_LEFT
    from pygame.locals import K_RIGHT
    from pygame.locals import K_SPACE
    from pygame.locals import K_UP
    from pygame.locals import K_a
    from pygame.locals import K_d
    from pygame.locals import K_g
    from pygame.locals import K_h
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

import manual_control

from carla.client import make_carla_client, VehicleControl
from carla.tcp import TCPConnectionError
from carla.util import print_over_same_line


VALID_SIDES = ('left', 'right')


class TrackLimitsManualControl(manual_control.CarlaGame):
    def __init__(self, carla_client, args):
        if not hasattr(args, 'waypoints_csv'):
            args.waypoints_csv = ''
        if not hasattr(args, 'waypoint_save_interval'):
            args.waypoint_save_interval = args.record_interval

        super(TrackLimitsManualControl, self).__init__(carla_client, args)
        self._track_limits_csv_path = args.track_limits_csv
        self._record_interval = args.record_interval
        self._current_side = args.default_side
        self._player_start = args.player_start
        self._track_points = {'left': [], 'right': []}
        self._is_recording_limits = False
        self._last_record_time = 0.0
        self._saved_sample_count = 0
        self._previous_keys = {}

    def _initialize_waypoints_csv(self):
        self._load_track_limits_csv()
        self._print_recording_help()

    def _close_waypoints_csv(self):
        if self._is_recording_limits:
            self._stop_recording_limits()

    def _on_new_episode(self):
        self._carla_settings.randomize_seeds()
        self._carla_settings.randomize_weather()
        scene = self.client.load_settings(self._carla_settings)
        if self._display_map:
            self._city_name = scene.map_name

        number_of_player_starts = len(scene.player_start_spots)
        if self._player_start is None:
            player_start = np.random.randint(number_of_player_starts)
        else:
            player_start = self._player_start
            if player_start < 0 or player_start >= number_of_player_starts:
                raise RuntimeError(
                    'player start {} is invalid; valid range is 0..{}'.format(
                        player_start,
                        number_of_player_starts - 1))

        print('Starting new episode at player start {}...'.format(player_start))
        self.client.start_episode(player_start)
        self._timer = manual_control.Timer()
        self._is_on_reverse = False
        self._last_waypoint_save_time = 0.0
        self._last_record_time = 0.0

    def _load_track_limits_csv(self):
        if not self._track_limits_csv_path:
            logging.info('track-limit recording disabled')
            return
        if not os.path.exists(self._track_limits_csv_path):
            logging.info('track-limit CSV will be created at %s',
                         self._track_limits_csv_path)
            return

        loaded = {'left': [], 'right': []}
        with open(self._track_limits_csv_path, 'r', newline='') as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                side = row.get('side', '').strip().lower()
                if side not in VALID_SIDES:
                    continue
                try:
                    point = {
                        'x': float(row['x']),
                        'y': float(row['y']),
                        'side': side,
                    }
                except (KeyError, TypeError, ValueError):
                    continue
                loaded[side].append(point)

        self._track_points = loaded
        logging.info(
            'loaded track limits from %s: %d left, %d right',
            self._track_limits_csv_path,
            len(self._track_points['left']),
            len(self._track_points['right']))

    def _write_track_limits_csv(self):
        if not self._track_limits_csv_path:
            return

        directory = os.path.dirname(os.path.abspath(self._track_limits_csv_path))
        if directory and not os.path.exists(directory):
            os.makedirs(directory)

        with open(self._track_limits_csv_path, 'w', newline='') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(['x', 'y', 'side'])
            for side in VALID_SIDES:
                for point in self._track_points[side]:
                    writer.writerow([
                        '{:.6f}'.format(point['x']),
                        '{:.6f}'.format(point['y']),
                        side,
                    ])

        logging.info(
            'saved track limits to %s: %d left, %d right',
            self._track_limits_csv_path,
            len(self._track_points['left']),
            len(self._track_points['right']))

    def _save_waypoint(self, player_measurements):
        if not self._is_recording_limits or not self._track_limits_csv_path:
            return

        current_time = time.time()
        if (self._record_interval > 0.0 and
                current_time - self._last_record_time < self._record_interval):
            return

        transform = player_measurements.transform
        point = {
            'x': transform.location.x,
            'y': transform.location.y,
            'side': self._current_side,
        }
        self._track_points[self._current_side].append(point)
        self._saved_sample_count += 1
        self._last_record_time = current_time

    def _get_keyboard_control(self, keys):
        if self._key_pressed_once(keys, K_h):
            self._print_recording_help()
        if self._key_pressed_once(keys, K_1):
            self._select_side('left')
        if self._key_pressed_once(keys, K_2):
            self._select_side('right')
        if self._key_pressed_once(keys, K_g):
            self._toggle_recording_limits()
        if self._key_pressed_once(keys, K_q):
            self._is_on_reverse = not self._is_on_reverse
        if self._key_pressed_once(keys, K_p):
            self._enable_autopilot = not self._enable_autopilot
        if self._key_pressed_once(keys, K_r):
            if self._is_recording_limits:
                self._stop_recording_limits()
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
        control.reverse = self._is_on_reverse
        return control

    def _key_pressed_once(self, keys, key):
        pressed = bool(keys[key])
        was_pressed = self._previous_keys.get(key, False)
        self._previous_keys[key] = pressed
        return pressed and not was_pressed

    def _apply_gamepad_control(self, control):
        if (self._gamepad is not None and
                self._gamepad_button_pressed_once(self._gamepad_restart_button)):
            if self._is_recording_limits:
                self._stop_recording_limits()
            return None

        return super(TrackLimitsManualControl, self)._apply_gamepad_control(control)

    def _select_side(self, side):
        if side == self._current_side:
            print('\nTrack-limit side already selected: {}'.format(side))
            return
        if self._is_recording_limits:
            self._stop_recording_limits()
        self._current_side = side
        print('\nSelected track-limit side: {}'.format(side))

    def _toggle_recording_limits(self):
        if self._is_recording_limits:
            self._stop_recording_limits()
        else:
            self._start_recording_limits()

    def _start_recording_limits(self):
        if not self._track_limits_csv_path:
            logging.warning('cannot record because --track-limits-csv is empty')
            return

        self._track_points[self._current_side] = []
        self._saved_sample_count = 0
        self._last_record_time = 0.0
        self._is_recording_limits = True
        print('\nRecording {} track limit; previous {} points were replaced.'.format(
            self._current_side,
            self._current_side))

    def _stop_recording_limits(self):
        self._is_recording_limits = False
        self._write_track_limits_csv()
        print('\nStopped recording {} track limit: {} point(s).'.format(
            self._current_side,
            len(self._track_points[self._current_side])))

    def _print_recording_help(self):
        print('\nTrack-limit recording controls:')
        print('  1: select left limit')
        print('  2: select right limit')
        print('  G: start/stop recording selected side')
        print('  H: show this help')
        print('  Output: {} (columns: x,y,side)'.format(
            self._track_limits_csv_path or 'disabled'))
        print('  Current side: {}, recording: {}'.format(
            self._current_side,
            'yes' if self._is_recording_limits else 'no'))

    def _recording_status(self):
        return 'limit {side} {status}, L/R pts {left}/{right}'.format(
            side=self._current_side,
            status='REC' if self._is_recording_limits else 'paused',
            left=len(self._track_points['left']),
            right=len(self._track_points['right']))

    def _print_player_measurements_map(
            self,
            player_measurements,
            map_position,
            lane_orientation):
        message = 'Step {step} ({fps:.1f} FPS): '
        message += 'Map Position ({map_x:.1f},{map_y:.1f}) '
        message += 'Lane Orientation ({ori_x:.1f},{ori_y:.1f}) '
        message += '{speed:.2f} km/h, '
        message += '{other_lane:.0f}% other lane, {offroad:.0f}% off-road, '
        message += '{recording}'
        message = message.format(
            map_x=map_position[0],
            map_y=map_position[1],
            ori_x=lane_orientation[0],
            ori_y=lane_orientation[1],
            step=self._timer.step,
            fps=self._timer.ticks_per_second(),
            speed=player_measurements.forward_speed * 3.6,
            other_lane=100 * player_measurements.intersection_otherlane,
            offroad=100 * player_measurements.intersection_offroad,
            recording=self._recording_status())
        print_over_same_line(message)

    def _print_player_measurements(self, player_measurements):
        message = 'Step {step} ({fps:.1f} FPS): '
        message += '{speed:.2f} km/h, '
        message += '{other_lane:.0f}% other lane, {offroad:.0f}% off-road, '
        message += '{recording}'
        message = message.format(
            step=self._timer.step,
            fps=self._timer.ticks_per_second(),
            speed=player_measurements.forward_speed * 3.6,
            other_lane=100 * player_measurements.intersection_otherlane,
            offroad=100 * player_measurements.intersection_offroad,
            recording=self._recording_status())
        print_over_same_line(message)


def main():
    argparser = argparse.ArgumentParser(
        description='CARLA Manual Track-Limit Recorder')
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
        help='throttle axis, usually RT on Xbox controllers (default: 5)')
    argparser.add_argument(
        '--gamepad-brake-axis',
        default=4,
        type=int,
        help='brake axis, usually LT on Xbox controllers (default: 4)')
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
        '--track-limits-csv',
        default='./track_limits.csv',
        help='CSV file for track-limit points (default: ./track_limits.csv)')
    argparser.add_argument(
        '--record-interval',
        default=0.1,
        type=float,
        help='seconds between recorded points; use 0 to save every frame (default: 0.1)')
    argparser.add_argument(
        '--default-side',
        choices=VALID_SIDES,
        default='left',
        help='initial side selected for recording (default: left)')
    argparser.add_argument(
        '--player-start',
        default=None,
        type=int,
        help='optional CARLA player start index; default chooses one randomly')
    args = argparser.parse_args()

    args.waypoints_csv = ''
    args.waypoint_save_interval = args.record_interval

    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(format='%(levelname)s: %(message)s', level=log_level)

    logging.info('listening to server %s:%s', args.host, args.port)

    print(__doc__)

    while True:
        try:
            with make_carla_client(args.host, args.port) as client:
                game = TrackLimitsManualControl(client, args)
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
