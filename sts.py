#!/usr/bin/env python3

import math
import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped


class SafeTrajectoryPlanner(Node):
    def __init__(self):
        super().__init__('safe_trajectory_planner')

        self.wheelbase = 0.33              # F1Tenth wheelbase (m)
        self.vehicle_radius = 0.28         # 차량을 원으로 근사한 반경 (m)
        self.safety_margin = 0.03          # 여유 마진 (m)

        self.max_speed = 10.0              # 최고 속도 (m/s)
        self.max_decel = 5.0               # 최대 감속 (m/s^2), 제동 성능 가정
        self.max_lat_acc = 10.0            # 횡가속 한계, 헤어핀/연속 S에서 속도 확보
        self.stop_buffer = 0.10            # 충돌 직전 여유 거리 (m)
        self.min_speed = 0.8               # 정지 대신 최소 주행 속도 (m/s)
        self.min_safe_stop = 0.30          # 이보다 짧으면 그냥 정지
        self.front_stop_angle = math.radians(25.0)  # 전방 안전 확인 각도(±25도)
        self.front_stop_lat_margin = 0.18   # 전방 정지시 좌우 허용 폭 (m)
        self.front_stop_max_dist = 0.45     # 전방 긴급 정지 최대 거리 (m)
        self.front_fov = math.radians(180.0)        # 전방(±75도) 값만 사용

        self.plan_distance = 2.2           # 긴 직선 후 헤어핀/연속 S 출구까지 미리 본다
        self.num_steps = 20                # 궤적 샘플 점 개수

        self.max_steer = math.radians(28.0)   # 최대 조향각 (rad)
        self.num_steer_samples = 14           # 샘플링할 조향각 개수
        self.curv_weight = 0.08               # |steer| 패널티 가중치 (직진성 유지, 코너 진입 여유)
        self.heading_hold_weight = 0.06       # 이전 조향과 차이 패널티 (휘청 방지, 완만한 선회 허용)
        self.clear_weight = 1.0               # 궤적 최소 여유거리 보너스
        self.wall_clear_pref = 0.40           # 벽과 이 정도는 떨어지도록 선호 (m, 차량 외곽 기준)
        self.wall_penalty_weight = 0.65       # 벽 근접 패널티 가중치
        self.left_pref_bias = 0.35            # 좌측 선호도 (충분히 여유 있으면 왼쪽 선택, 강화)
        self.left_bias_clear_floor = 0.20     # 좌측 편향 적용 여유 바닥을 더 키움
        self.left_force_gain = 0.25           # 여유가 충분한 좌측 궤적에 추가 가중치
        self.left_min_clear_needed = 0.12     # 좌측 선택 시 차량 외곽 기준 최소 여유 요구 (완화)
        self.left_narrow_penalty = 0.6        # 좌측이 좁을 때 패널티 (완화)
        self.left_lock_horizon = 6            # 좌측 선택 후 유지하려는 사이클 수
        self.left_lock_bonus = 0.35           # 좌측 유지 보너스 (랜덤 흔들림 완화)
        self.left_stick_bonus = 0.30          # 직전 좌측 조향 유지 성향 보너스
        self.left_switch_penalty = 0.60       # 좌측 유지 중 우측 전환 패널티
        self.left_bias_log_thresh = 1e-3      # 좌측 편향 로그 임계값
        self.corner_slow_gain = 0.5          # 조향각 비례 추가 감속 계수 (코너 속도 더 확보)
        self.drift_slip_gain = 0.45                  # drift: 곡률을 느슨하게 보정해 밀림 고려 (직진성 강화)
        self.drift_bonus_weight = 0.015              # drift: 큰 횡가속 궤적 선호 보너스
        self.drift_bonus_cap = 30.0                  # drift 보너스 횡가속 상한 (m/s^2)

        self.steering_smooth_alpha = 0.5      # 조향 스무딩 (0~1, 낮을수록 더 부드럽게)
        self.max_steer_rate = math.radians(5.0)  # 한 사이클당 최대 조향 변화량 제한
        self.steer_flip_boost = 3.0           # 좌/우 방향 전환 시 조향 변화 한계를 더 빠르게 허용 (강화)
        self.prev_steer = 0.0
        self.left_lock = 0                    # 좌측 선택 유지용 카운터

        # 조향각 후보들 미리 계산
        self.steering_samples = np.linspace(
            -self.max_steer, self.max_steer, self.num_steer_samples
        )

        self.scan_topic = '/scan'
        self.drive_topic = '/drive'

        self.scan_sub = self.create_subscription(
            LaserScan,
            self.scan_topic,
            self.scan_callback,
            1
        )

        self.drive_pub = self.create_publisher(
            AckermannDriveStamped,
            self.drive_topic,
            1
        )

        self.get_logger().info("SafeTrajectoryPlanner node initialized")

    def scan_callback(self, scan_msg: LaserScan):
        # 좌측 유지 카운터 감소
        if self.left_lock > 0:
            self.left_lock -= 1

        # 1. LiDAR → 장애물 포인트 (앞쪽만)
        ranges = np.array(scan_msg.ranges, dtype=np.float32)
        angles = scan_msg.angle_min + np.arange(len(ranges)) * scan_msg.angle_increment

        valid = np.isfinite(ranges)
        ranges = ranges[valid]
        angles = angles[valid]

        # 성능/안정화를 위해 라이다 포인트를 절반만 사용
        ranges = ranges[::2]
        angles = angles[::2]

        # 라이다 전방(±front_fov/2) 구간만 사용
        front_mask = np.abs(angles) <= 0.5 * self.front_fov
        ranges = ranges[front_mask]
        angles = angles[front_mask]

        xs = ranges * np.cos(angles)
        ys = ranges * np.sin(angles)

        # 장애물 포인트가 아예 없으면 직진 max speed
        if xs.size == 0:
            steer = self._smooth_steering(0.0)
            speed = self.max_speed
            self._publish_cmd(steer, speed)
            return

        # 전방 중앙부 거리만으로 즉시 감속/정지 판단
        center_mask = np.abs(angles) <= self.front_stop_angle
        if np.any(center_mask):
            cx = xs[center_mask]
            cy = ys[center_mask]
            lane_mask = np.abs(cy) <= self.front_stop_lat_margin
            cx = cx[lane_mask]
            if cx.size > 0:
                front_min = float(np.min(cx))
                if front_min < self.front_stop_max_dist:
                    steer_cmd = self._smooth_steering(0.0)
                    speed_cmd = 0.0 if front_min < self.min_safe_stop else self.min_speed
                    self._publish_cmd(steer_cmd, speed_cmd)
                    return

        obstacles = np.stack((xs, ys), axis=1)  # (N, 2)

        # 2. 각 조향각 후보에 대해 궤적 안전도 평가
        best_score = -1e9
        best_delta = 0.0
        best_safe_dist = 0.0
        best_min_clear = 0.0
        best_left_bias = 0.0
        best_clear_ratio = 0.0
        best_left_lock_bonus = 0.0
        best_left_penalty = 0.0
        best_left_allow_ratio = 0.0
        best_left_stick_bonus = 0.0
        best_left_switch_penalty = 0.0

        for delta in self.steering_samples:
            safe_dist, min_clear = self.evaluate_trajectory(delta, obstacles, self.drift_slip_gain)
            if safe_dist < self.min_safe_stop:
                continue

            # score: 안전거리 - 곡률 패널티
            clearance_eff = max(min_clear - (self.vehicle_radius + self.safety_margin), 0.0)
            clearance_bonus = clearance_eff
            wall_gap = max(self.wall_clear_pref - clearance_eff, 0.0)
            # drift: 예상 횡가속이 큰 궤적은 보너스 부여
            # 예상 속도는 안전거리 기반 제동 한계와 최고속 중 최소값
            avail_dist_est = max(safe_dist - self.stop_buffer, 0.0)
            if avail_dist_est <= 0.0:
                v_est = self.min_speed
            else:
                v_est = min(self.max_speed, math.sqrt(2.0 * self.max_decel * avail_dist_est))
            lat_acc_est = v_est * v_est * abs(math.tan(delta) / self.wheelbase)
            drift_bonus = self.drift_bonus_weight * min(lat_acc_est, self.drift_bonus_cap)
            stability_penalty = self.heading_hold_weight * abs(delta - self.prev_steer)

            # 좌측 선호는 여유가 충분할 때만 조금 반영해, 좁은 왼쪽 길보다 넓은 오른쪽 길을 우선
            clear_ratio = 0.0
            if self.wall_clear_pref > 1e-6:
                widened_clear = clearance_eff + self.left_bias_clear_floor
                clear_ratio = max(min(widened_clear / self.wall_clear_pref, 1.0), 0.0)
            left_gap_deficit = max(self.left_min_clear_needed - clearance_eff, 0.0)
            left_allow_ratio = 0.0
            if self.left_min_clear_needed > 1e-6:
                left_allow_ratio = max(
                    min((clearance_eff + self.left_bias_clear_floor) / self.left_min_clear_needed, 1.0),
                    0.0,
                )
            left_allowed = left_gap_deficit < 1e-6
            left_bias = self.left_pref_bias * (delta / self.max_steer) * clear_ratio * left_allow_ratio if delta > 0.0 else 0.0
            # 좌측이 충분히 안전하면 추가 가중치로 확실히 왼쪽을 선택
            left_force_bonus = 0.0
            if left_allow_ratio > 0.25 and delta > 0.0 and safe_dist > self.min_safe_stop:
                left_force_bonus = self.left_force_gain * clear_ratio * left_allow_ratio * (safe_dist / self.plan_distance)
            # 좌측이 좁을 때는 패널티를 줘 충돌 위험을 회피
            left_narrow_penalty = 0.0
            if delta > 0.0 and left_gap_deficit > 0.0:
                left_narrow_penalty = self.left_narrow_penalty * left_gap_deficit
            # 이전에 좌측을 선택했다면 좌측 유지 보너스 부여해 랜덤 흔들림 감소 (좁으면 미적용)
            left_lock_bonus = 0.0
            if self.left_lock > 0 and delta > 0.0 and left_allow_ratio > 0.25:
                left_lock_bonus = self.left_lock_bonus * clear_ratio * left_allow_ratio
            # 직전 좌측 조향을 유지하려는 성향(휘청 방지), 반대로 우측 전환에 패널티
            prev_leftish = (self.prev_steer > 0.02) or (self.left_lock > 0)
            left_stick_bonus = 0.0
            left_switch_penalty = 0.0
            if prev_leftish:
                if delta > 0.0:
                    left_stick_bonus = self.left_stick_bonus * left_allow_ratio * clear_ratio
                else:
                    left_switch_penalty = self.left_switch_penalty * max(1.0 - clear_ratio, 0.3)

            score = (
                safe_dist
                + self.clear_weight * clearance_bonus
                - self.curv_weight * abs(delta)
                - self.wall_penalty_weight * wall_gap
                - stability_penalty
                + drift_bonus
                + left_bias
                + left_force_bonus
                + left_lock_bonus
                + left_stick_bonus
                - left_narrow_penalty
                - left_switch_penalty
            )

            if score > best_score + 1e-6:
                choose = True
            elif math.isclose(score, best_score, rel_tol=1e-6, abs_tol=1e-6):
                # 동점이면 더 멀리 안전한 궤적 우선, 그다음 더 넓은 궤적, 마지막에 좌측
                if safe_dist > best_safe_dist + 1e-6:
                    choose = True
                elif math.isclose(safe_dist, best_safe_dist, rel_tol=1e-6, abs_tol=1e-6):
                    if min_clear > best_min_clear + 1e-6:
                        choose = True
                    elif math.isclose(min_clear, best_min_clear, rel_tol=1e-6, abs_tol=1e-6):
                        choose = delta > best_delta
                    else:
                        choose = False
                else:
                    choose = False
            else:
                choose = False

            if choose:
                best_score = score
                best_delta = float(delta)
                best_safe_dist = float(safe_dist)
                best_min_clear = float(min_clear)
                best_left_bias = float(left_bias)
                best_clear_ratio = float(clear_ratio)
                best_left_lock_bonus = float(left_lock_bonus)
                best_left_penalty = float(left_narrow_penalty)
                best_left_allow_ratio = float(left_allow_ratio)
                best_left_stick_bonus = float(left_stick_bonus)
                best_left_switch_penalty = float(left_switch_penalty)

        # 3. 안전한 궤적이 없으면 정지
        if best_score < 0:
            # 가장 안전하지 않더라도 최소 속도로 직진
            steer_cmd = self._smooth_steering(0.0)
            speed_cmd = self.min_speed
        else:
            if best_left_bias > self.left_bias_log_thresh and best_delta > 0.0:
                self.get_logger().info(
                    "Left bias applied: steer=%.3frad, bias=%.3f, clear_ratio=%.2f, safe_dist=%.2fm"
                    % (best_delta, best_left_bias, best_clear_ratio, best_safe_dist)
                )
            # 조향각 (raw)
            steer_cmd_raw = best_delta

            # 안전거리에서 허용 가능한 최대 속도 계산
            avail_dist = max(best_safe_dist - self.stop_buffer, 0.0)
            if avail_dist <= 0.0:
                speed_cmd = self.min_speed
            else:
                v_max_safe = math.sqrt(2.0 * self.max_decel * avail_dist)
                speed_cmd = min(self.max_speed, v_max_safe)

            # 코너에서 바깥쪽으로 밀리지 않도록 곡률 기반 속도 제한 추가
            v_limit_curve = float('inf')
            k = math.tan(steer_cmd_raw) / self.wheelbase
            if abs(k) > 1e-4:
                v_curve = math.sqrt(max(self.max_lat_acc / (abs(k) + 1e-6), 0.0))
                v_limit_curve = v_curve
                speed_cmd = min(speed_cmd, v_curve)

            # 여유 공간이 넓은 궤적은 약간 더 가속해 Out-In 라인을 유지
            lat_clear = max(best_min_clear - (self.vehicle_radius + self.safety_margin), 0.0)
            lat_clear = min(lat_clear, 3.0)  # 과도한 보너스 방지
            if lat_clear > 0.0 and speed_cmd > 0.0:
                clear_bonus = min(lat_clear * 1.0, 2.5)
                speed_cmd = min(self.max_speed, speed_cmd + clear_bonus)
                if v_limit_curve < float('inf'):
                    speed_cmd = min(speed_cmd, v_limit_curve)

            # 코너 접근 시 추가 감속: 조향각 비율에 따라 속도 스케일
            steer_ratio = min(abs(steer_cmd_raw) / self.max_steer, 1.0)
            if speed_cmd > 0.0 and steer_ratio > 1e-3:
                # 이미 곡률 제한에 걸린 경우 감속을 덜 적용해 코너 속도를 확보
                slow_gain = self.corner_slow_gain * (0.55 if v_limit_curve < float('inf') else 1.0)
                slow_factor = max(0.65, 1.0 - slow_gain * steer_ratio)
                speed_cmd = max(self.min_speed, speed_cmd * slow_factor)

            # 조향 스무딩
            steer_cmd = self._smooth_steering(steer_cmd_raw)

            # 좌측 유지 카운터 업데이트 및 로그: 좌측 후보가 선택된 경우
            if steer_cmd_raw > 0.0:
                self.left_lock = self.left_lock_horizon
                if best_left_bias > self.left_bias_log_thresh:
                    self.get_logger().info(
                        "Left bias applied: steer_raw=%.3frad, steer_cmd=%.3frad, bias=%.3f, allow=%.2f, stick=%.3f, lock_bonus=%.3f, left_penalty=%.3f, switch_penalty=%.3f, clear_ratio=%.2f, safe_dist=%.2fm, steer_left=%s, lock=%d"
                        % (
                            steer_cmd_raw,
                            steer_cmd,
                            best_left_bias,
                            best_left_allow_ratio,
                            best_left_stick_bonus,
                            best_left_lock_bonus,
                            best_left_penalty,
                            best_left_switch_penalty,
                            best_clear_ratio,
                            best_safe_dist,
                            "yes" if steer_cmd > 0.0 else "no (rate-limit smoothing)",
                            self.left_lock,
                        )
                    )
            elif self.left_lock > 0:
                # 좌측 유지 중인데 우측으로 돌면 카운터 감소 가속
                self.left_lock = max(0, self.left_lock - 2)

        self._publish_cmd(steer_cmd, speed_cmd)

    def evaluate_trajectory(self, delta: float, obstacles: np.ndarray, slip_gain: float = 0.0):
        if obstacles.shape[0] == 0:
            return self.plan_distance, float('inf')

        k_nom = math.tan(delta) / self.wheelbase  # 곡률
        # drift: slip을 고려해 실제 궤적이 더 완만해진다고 가정
        k = k_nom / (1.0 + slip_gain * abs(k_nom) + 1e-6)
        s_samples = np.linspace(0.0, self.plan_distance, self.num_steps)

        if abs(k) < 1e-3:
            # 직진에 가까움
            xs = s_samples
            ys = np.zeros_like(s_samples)
        else:
            inv_k = 1.0 / k
            ks = k * s_samples
            xs = inv_k * np.sin(ks)
            ys = inv_k * (1.0 - np.cos(ks))

        obs_x = obstacles[:, 0]
        obs_y = obstacles[:, 1]

        rad_safe = self.vehicle_radius + self.safety_margin
        rad_safe2 = rad_safe * rad_safe

        min_clear = float('inf')
        # 각 샘플 점마다 장애물과의 최소 거리 검사
        for s, x, y in zip(s_samples, xs, ys):
            dx = obs_x - x
            dy = obs_y - y
            dist2 = dx * dx + dy * dy
            dist2_min = float(np.min(dist2))
            min_clear = min(min_clear, math.sqrt(dist2_min))
            if dist2_min < rad_safe2:
                # 이 지점에서 처음으로 충돌 반경 진입
                return float(s), min_clear

        # 끝까지 충돌 없음
        return self.plan_distance, min_clear

    def _smooth_steering(self, new_angle: float) -> float:
        a = self.steering_smooth_alpha
        blended = a * new_angle + (1.0 - a) * self.prev_steer

        # 한 사이클당 조향 변화량을 제한해 미끄러운 노면에서 휘청거림 완화
        delta = blended - self.prev_steer
        flip_boost = self.steer_flip_boost if (new_angle * self.prev_steer < 0.0) else 1.0
        max_step = self.max_steer_rate * flip_boost
        if abs(delta) > max_step:
            blended = self.prev_steer + math.copysign(max_step, delta)

        self.prev_steer = blended
        return blended

    def _publish_cmd(self, steering: float, speed: float):
        msg = AckermannDriveStamped()
        msg.drive.steering_angle = float(steering)
        msg.drive.speed = -float(speed)
        msg.drive.steering_angle_velocity = 0.0
        msg.drive.acceleration = 0.0
        msg.drive.jerk = 0.0
        self.drive_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = SafeTrajectoryPlanner()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

이 코드 분석해봐
