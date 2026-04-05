"""
PINN 기반 IMU 관성항법 모델 -- 종합 평가 코드
================================================
Google Colab 환경에서 실행.
data_pipeline.py, model.py, train.py와 함께 사용.

평가 항목:
  1. Step-wise 메트릭 (RMSE, angular error, 상관계수, 잔차)
  2. 궤적 복원 및 ATE / RTE / 드리프트율
  3. Physics constraint 위반 분석
  4. Baseline 비교 (PINN vs Linear vs Naive DR)
  5. Publication-quality 시각화

사용법 (Colab):
    from evaluate import main
    main()
"""

import os
import json
import time
import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as ticker


# ============================================================
# 0. 쿼터니언 유틸리티 (NumPy)
# ============================================================

def _quat_normalize_np(q: np.ndarray) -> np.ndarray:
    """단위 쿼터니언 정규화. q: (..., 4) [qx, qy, qz, qw]."""
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    norm = np.where(norm < 1e-10, 1.0, norm)
    return q / norm


def _quat_multiply_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton convention 쿼터니언 곱. (..., 4) [qx, qy, qz, qw]."""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    return np.stack([qx, qy, qz, qw], axis=-1)


def _quat_to_rotation_matrix_np(q: np.ndarray) -> np.ndarray:
    """쿼터니언 -> 3x3 회전 행렬. q: (4,) [qx, qy, qz, qw]. Returns (3, 3)."""
    q = _quat_normalize_np(q)
    qx, qy, qz, qw = q[0], q[1], q[2], q[3]
    R = np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz),  2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),       1 - 2*(qx*qx + qy*qy)],
    ])
    return R


def _quat_angular_error_np(q_pred: np.ndarray, q_gt: np.ndarray) -> np.ndarray:
    """두 쿼터니언 사이의 각도 오차 (degrees). shapes: (N, 4) [qx, qy, qz, qw].

    angular_error = 2 * arccos(|q_pred . q_gt|)
    """
    dot = np.sum(q_pred * q_gt, axis=-1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    angle_rad = 2.0 * np.arccos(dot)
    return np.degrees(angle_rad)


# ============================================================
# 1. Evaluator 클래스
# ============================================================

class Evaluator:
    """PINN IMU 모델의 종합 평가를 수행한다.

    학습된 모델, 데이터, scaler를 받아서
    step-wise 메트릭, 궤적 복원, physics 위반, baseline 비교를 수행하고
    시각화를 생성한다.

    Args:
        model: 학습된 PINNModel
        test_loader: 테스트 DataLoader (셔플 OFF, 시간순)
        test_df: 테스트 DataFrame (원본 -- 절대 위치/자세 포함)
        scaler_x: 입력 정규화 파라미터
        scaler_y: 출력 정규화 파라미터
        device: torch.device
        save_dir: 시각화 저장 경로
    """

    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        test_df,
        scaler_x,
        scaler_y,
        device: torch.device = None,
        save_dir: str = "./evaluation_results",
    ):
        self.model = model
        self.test_loader = test_loader
        self.test_df = test_df
        self.scaler_x = scaler_x
        self.scaler_y = scaler_y
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.model.to(self.device)
        self.model.eval()

        # 캐시: 모델 예측을 한 번만 수행
        self._pred_norm = None    # 정규화된 예측 (N, 7)
        self._gt_norm = None      # 정규화된 GT (N, 7)
        self._input_norm = None   # 정규화된 입력 (N, 7)
        self._pred_real = None    # 실제 단위 예측 (N, 7)
        self._gt_real = None      # 실제 단위 GT (N, 7)
        self._input_real = None   # 실제 단위 입력 (N, 7)

        # 결과 저장소
        self.results: Dict = {}

    # --------------------------------------------------------
    # 예측 수행 (캐시)
    # --------------------------------------------------------

    def _run_inference(self) -> None:
        """테스트 데이터에 대한 예측을 수행하고 캐시한다."""
        if self._pred_norm is not None:
            return  # 이미 수행됨

        all_pred, all_gt, all_input = [], [], []

        with torch.no_grad():
            for x_batch, y_batch in self.test_loader:
                x_batch = x_batch.to(self.device, non_blocking=True)
                pred = self.model(x_batch)
                all_pred.append(pred.cpu().numpy())
                all_gt.append(y_batch.numpy())
                all_input.append(x_batch.cpu().numpy())

        self._pred_norm = np.concatenate(all_pred, axis=0)   # (N, 7)
        self._gt_norm = np.concatenate(all_gt, axis=0)       # (N, 7)
        self._input_norm = np.concatenate(all_input, axis=0) # (N, 7)

        # 역정규화
        self._pred_real = self.scaler_y.inverse_transform(self._pred_norm)
        self._gt_real = self.scaler_y.inverse_transform(self._gt_norm)
        self._input_real = self.scaler_x.inverse_transform(self._input_norm)

        print(f"[평가] 테스트 샘플 수: {len(self._pred_norm)}")

    # ========================================================
    # 1. Step-wise 메트릭
    # ========================================================

    def compute_stepwise_metrics(self) -> Dict:
        """각 타임스텝별 예측 정확도를 계산한다.

        Returns:
            dict:
                pos_rmse_xyz: (3,) -- dx, dy, dz 각각의 RMSE
                pos_rmse_total: float -- 전체 위치 RMSE
                angular_error_mean: float -- 평균 각도 오차 (deg)
                angular_error_std: float
                angular_error_median: float
                angular_errors: (N,) -- 개별 각도 오차
                correlation_pos: (3,) -- dx, dy, dz 상관계수
                correlation_quat: (4,) -- dqx, dqy, dqz, dqw 상관계수
                residuals_pos: (N, 3) -- 위치 잔차
                residuals_quat: (N, 4) -- 자세 잔차
        """
        self._run_inference()

        pred = self._pred_real
        gt = self._gt_real

        # --- 위치 RMSE ---
        pos_residuals = pred[:, :3] - gt[:, :3]  # (N, 3)
        pos_rmse_xyz = np.sqrt(np.mean(pos_residuals ** 2, axis=0))  # (3,)
        pos_rmse_total = np.sqrt(np.mean(np.sum(pos_residuals ** 2, axis=1)))

        # --- 쿼터니언 angular error ---
        pred_quat = _quat_normalize_np(pred[:, 3:7])
        gt_quat = _quat_normalize_np(gt[:, 3:7])
        angular_errors = _quat_angular_error_np(pred_quat, gt_quat)  # (N,) deg

        # --- 상관계수 ---
        corr_pos = np.array([
            np.corrcoef(pred[:, i], gt[:, i])[0, 1] for i in range(3)
        ])
        corr_quat = np.array([
            np.corrcoef(pred[:, 3 + i], gt[:, 3 + i])[0, 1] for i in range(4)
        ])

        # --- 쿼터니언 잔차 ---
        quat_residuals = pred[:, 3:7] - gt[:, 3:7]  # (N, 4)

        results = {
            "pos_rmse_xyz": pos_rmse_xyz,
            "pos_rmse_total": pos_rmse_total,
            "angular_error_mean": float(np.mean(angular_errors)),
            "angular_error_std": float(np.std(angular_errors)),
            "angular_error_median": float(np.median(angular_errors)),
            "angular_error_p95": float(np.percentile(angular_errors, 95)),
            "angular_errors": angular_errors,
            "correlation_pos": corr_pos,
            "correlation_quat": corr_quat,
            "residuals_pos": pos_residuals,
            "residuals_quat": quat_residuals,
        }
        self.results["stepwise"] = results
        return results

    # ========================================================
    # 2. 궤적 복원
    # ========================================================

    def reconstruct_trajectory(
        self,
        delta_pos: np.ndarray,
        delta_quat: np.ndarray,
        init_pos: np.ndarray = None,
        init_quat: np.ndarray = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """상대 변화량을 누적하여 절대 궤적을 복원한다.

        body frame 변위를 world frame으로 변환한 뒤 누적한다.
          pos[i] = pos[i-1] + R(q[i-1]) @ delta_pos[i]
          q[i]   = q[i-1] * delta_quat[i]

        Args:
            delta_pos: (N, 3) -- body frame 변위 [dx, dy, dz]
            delta_quat: (N, 4) -- 상대 회전 [dqx, dqy, dqz, dqw]
            init_pos: (3,) -- 초기 위치 (None이면 GT 첫 값)
            init_quat: (4,) -- 초기 자세 (None이면 GT 첫 값)

        Returns:
            (positions, quaternions): 각각 (N+1, 3), (N+1, 4)
        """
        N = len(delta_pos)

        # 초기값 설정
        if init_pos is None:
            if self.test_df is not None and "x" in self.test_df.columns:
                init_pos = np.array([
                    self.test_df["x"].iloc[0],
                    self.test_df["y"].iloc[0],
                    self.test_df["z"].iloc[0],
                ])
            else:
                init_pos = np.zeros(3)

        if init_quat is None:
            if self.test_df is not None and "qx" in self.test_df.columns:
                init_quat = np.array([
                    self.test_df["qx"].iloc[0],
                    self.test_df["qy"].iloc[0],
                    self.test_df["qz"].iloc[0],
                    self.test_df["qw"].iloc[0],
                ])
            else:
                init_quat = np.array([0.0, 0.0, 0.0, 1.0])

        positions = np.zeros((N + 1, 3))
        quaternions = np.zeros((N + 1, 4))
        positions[0] = init_pos
        quaternions[0] = _quat_normalize_np(init_quat)

        for i in range(N):
            # 현재 자세의 회전 행렬 (body -> world)
            R = _quat_to_rotation_matrix_np(quaternions[i])

            # body frame 변위를 world frame으로 변환
            dp_world = R @ delta_pos[i]
            positions[i + 1] = positions[i] + dp_world

            # 자세 갱신: q[i+1] = q[i] * dq[i]
            dq = _quat_normalize_np(delta_quat[i])
            quaternions[i + 1] = _quat_normalize_np(
                _quat_multiply_np(quaternions[i], dq)
            )

        return positions, quaternions

    def _get_gt_trajectory(self) -> Tuple[np.ndarray, np.ndarray]:
        """GT 절대 궤적을 테스트 DataFrame에서 추출한다.

        Returns:
            (gt_pos, gt_quat): (M, 3), (M, 4) -- M = len(test_df)
        """
        df = self.test_df
        gt_pos = df[["x", "y", "z"]].values     # (M, 3)
        gt_quat = df[["qx", "qy", "qz", "qw"]].values  # (M, 4)
        return gt_pos, gt_quat

    def compute_trajectory_metrics(self) -> Dict:
        """궤적 복원 후 ATE, RTE, 드리프트율 등을 계산한다.

        Returns:
            dict:
                ate_pos: ATE (Absolute Trajectory Error) -- position RMSE
                ate_rot: ATE -- rotation (mean angular error, deg)
                rte_pos_mean: RTE 위치 평균
                rte_pos_std: RTE 위치 표준편차
                rte_rot_mean: RTE 자세 평균 (deg)
                final_pos_error: 최종 위치 오차 (m)
                drift_rate: 시간당 위치 오차 증가율 (m/s)
                pred_trajectory: (N+1, 3) 복원 궤적
                gt_trajectory: (M, 3) GT 궤적
                pos_errors_over_time: (min(N+1, M), ) 시간별 위치 오차
        """
        self._run_inference()

        pred = self._pred_real
        gt_real = self._gt_real

        # --- PINN 궤적 복원 ---
        pred_traj, pred_quats = self.reconstruct_trajectory(
            pred[:, :3], pred[:, 3:7]
        )

        # --- GT 궤적 복원 (상대값으로부터) ---
        gt_traj, gt_quats = self.reconstruct_trajectory(
            gt_real[:, :3], gt_real[:, 3:7]
        )

        # --- 비교를 위해 직접 추출한 GT 궤적과도 비교 ---
        gt_abs_pos, gt_abs_quat = self._get_gt_trajectory()

        # 길이 맞추기 (복원 궤적은 N+1, GT DataFrame은 N개 행)
        # 복원 궤적의 첫 점은 GT 첫 점과 동일하므로, 1:N+1과 test_df를 비교
        n_compare = min(len(pred_traj), len(gt_abs_pos))

        # --- ATE (Absolute Trajectory Error) ---
        pos_errors = np.linalg.norm(
            pred_traj[:n_compare] - gt_abs_pos[:n_compare], axis=1
        )
        ate_pos = float(np.sqrt(np.mean(pos_errors ** 2)))

        # 자세 ATE
        rot_errors = _quat_angular_error_np(
            pred_quats[:n_compare], gt_abs_quat[:n_compare]
        )
        ate_rot = float(np.mean(rot_errors))

        # --- RTE (Relative Trajectory Error) ---
        # 100 스텝 간격으로 상대 오차 계산
        rte_window = min(100, n_compare // 5)
        rte_pos_list = []
        rte_rot_list = []
        for i in range(0, n_compare - rte_window, rte_window // 2):
            j = i + rte_window
            # 예측 상대 변위
            pred_rel = pred_traj[j] - pred_traj[i]
            gt_rel = gt_abs_pos[j] - gt_abs_pos[i]  # 수정: 직접 GT 사용
            rte_pos_list.append(np.linalg.norm(pred_rel - gt_rel))

            rte_rot_list.append(_quat_angular_error_np(
                pred_quats[j:j+1], gt_abs_quat[j:j+1]
            )[0])

        rte_pos = np.array(rte_pos_list) if rte_pos_list else np.array([0.0])
        rte_rot = np.array(rte_rot_list) if rte_rot_list else np.array([0.0])

        # --- 최종 위치 오차 ---
        final_pos_error = float(np.linalg.norm(
            pred_traj[n_compare - 1] - gt_abs_pos[n_compare - 1]
        ))

        # --- 드리프트율 ---
        # dt 열이 있으면 실제 경과 시간 사용, 없으면 스텝 수 기반
        if "dt" in self.test_df.columns:
            total_time = float(self.test_df["dt"].sum())
        elif "t" in self.test_df.columns:
            total_time = float(
                self.test_df["t"].iloc[-1] - self.test_df["t"].iloc[0]
            )
        else:
            total_time = float(n_compare) * 0.02  # 50 Hz 기본 가정

        drift_rate = final_pos_error / max(total_time, 1e-6)

        # --- 궤적 길이 ---
        gt_path_length = float(np.sum(np.linalg.norm(
            np.diff(gt_abs_pos[:n_compare], axis=0), axis=1
        )))
        drift_pct = (final_pos_error / max(gt_path_length, 1e-6)) * 100.0

        results = {
            "ate_pos": ate_pos,
            "ate_rot": ate_rot,
            "rte_pos_mean": float(np.mean(rte_pos)),
            "rte_pos_std": float(np.std(rte_pos)),
            "rte_rot_mean": float(np.mean(rte_rot)),
            "rte_rot_std": float(np.std(rte_rot)),
            "final_pos_error": final_pos_error,
            "drift_rate_m_per_s": drift_rate,
            "drift_pct": drift_pct,
            "total_time_s": total_time,
            "gt_path_length_m": gt_path_length,
            "pred_trajectory": pred_traj,
            "pred_quaternions": pred_quats,
            "gt_trajectory": gt_abs_pos,
            "gt_quaternions": gt_abs_quat,
            "gt_reconstructed_traj": gt_traj,
            "pos_errors_over_time": pos_errors,
            "rot_errors_over_time": rot_errors,
        }
        self.results["trajectory"] = results
        return results

    # ========================================================
    # 3. Physics Constraint 위반 분석
    # ========================================================

    def analyze_physics_violations(
        self,
        max_speed: float = 1.5,
        max_omega: float = 1.0,
        dt_nominal: float = 0.02,
    ) -> Dict:
        """물리 제약 위반을 분석한다.

        Args:
            max_speed: 최대 속도 (m/s)
            max_omega: 최대 각속도 (rad/s)
            dt_nominal: 명목 타임스텝 (s)

        Returns:
            dict: non-holonomic, magnitude, quaternion norm 위반 통계
        """
        self._run_inference()
        pred = self._pred_real
        N = len(pred)

        # --- Non-holonomic 위반 ---
        # body frame에서 lateral(y) 및 vertical(z) 속도
        nh_violations_y = []
        nh_violations_z = []
        for i in range(N):
            dq = _quat_normalize_np(pred[i, 3:7])
            R = _quat_to_rotation_matrix_np(dq)
            v_body = R.T @ pred[i, :3]
            nh_violations_y.append(abs(v_body[1]))
            nh_violations_z.append(abs(v_body[2]))

        nh_violations_y = np.array(nh_violations_y)
        nh_violations_z = np.array(nh_violations_z)

        # 위반 임계값: 최대 변위의 10%
        nh_threshold = max_speed * dt_nominal * 0.1
        nh_violation_rate = float(np.mean(
            (nh_violations_y > nh_threshold) | (nh_violations_z > nh_threshold)
        ))

        # --- Magnitude 위반 ---
        max_dx = max_speed * dt_nominal * 1.5  # 여유 포함
        max_dq_vec = math.sin(max_omega * dt_nominal / 2) * 1.5

        pos_mag = np.abs(pred[:, :3])
        quat_mag = np.abs(pred[:, 3:6])  # qx, qy, qz만

        pos_violations = np.any(pos_mag > max_dx, axis=1)
        quat_violations = np.any(quat_mag > max_dq_vec, axis=1)
        mag_violation_rate = float(np.mean(pos_violations | quat_violations))

        # --- Quaternion norm 편차 ---
        quat_norms = np.linalg.norm(pred[:, 3:7], axis=1)
        quat_norm_deviation = np.abs(quat_norms - 1.0)

        results = {
            "nh_violation_rate": nh_violation_rate,
            "nh_violations_y_mean": float(np.mean(nh_violations_y)),
            "nh_violations_y_max": float(np.max(nh_violations_y)),
            "nh_violations_z_mean": float(np.mean(nh_violations_z)),
            "nh_violations_z_max": float(np.max(nh_violations_z)),
            "nh_violations_y": nh_violations_y,
            "nh_violations_z": nh_violations_z,
            "mag_violation_rate": mag_violation_rate,
            "pos_violation_count": int(np.sum(pos_violations)),
            "quat_violation_count": int(np.sum(quat_violations)),
            "quat_norm_mean": float(np.mean(quat_norms)),
            "quat_norm_std": float(np.std(quat_norms)),
            "quat_norm_deviation_mean": float(np.mean(quat_norm_deviation)),
            "quat_norm_deviation_max": float(np.max(quat_norm_deviation)),
            "quat_norms": quat_norms,
        }
        self.results["physics"] = results
        return results

    # ========================================================
    # 4. Baseline 비교
    # ========================================================

    def compare_baselines(
        self,
        baseline_model: nn.Module = None,
        checkpoint_path: str = None,
    ) -> Dict:
        """PINN, Baseline(Linear), Naive Dead Reckoning을 비교한다.

        Args:
            baseline_model: 학습된 BaselineModel (None이면 새로 생성하여 비교 불가 표시)
            checkpoint_path: baseline 체크포인트 경로

        Returns:
            dict: 각 방법별 궤적 및 메트릭
        """
        self._run_inference()
        gt_abs_pos, gt_abs_quat = self._get_gt_trajectory()

        # --- (A) PINN 궤적 (이미 계산됨) ---
        if "trajectory" not in self.results:
            self.compute_trajectory_metrics()

        pinn_traj = self.results["trajectory"]["pred_trajectory"]
        pinn_ate = self.results["trajectory"]["ate_pos"]
        pinn_final = self.results["trajectory"]["final_pos_error"]

        # --- (B) Baseline (Linear) 궤적 ---
        baseline_traj = None
        baseline_ate = None
        baseline_final = None

        if baseline_model is not None:
            baseline_model.to(self.device)
            baseline_model.eval()

            all_pred = []
            with torch.no_grad():
                for x_batch, _ in self.test_loader:
                    x_batch = x_batch.to(self.device)
                    pred = baseline_model(x_batch)
                    all_pred.append(pred.cpu().numpy())
            bl_pred_norm = np.concatenate(all_pred, axis=0)
            bl_pred_real = self.scaler_y.inverse_transform(bl_pred_norm)

            baseline_traj, _ = self.reconstruct_trajectory(
                bl_pred_real[:, :3], bl_pred_real[:, 3:7]
            )
            n_cmp = min(len(baseline_traj), len(gt_abs_pos))
            bl_errors = np.linalg.norm(
                baseline_traj[:n_cmp] - gt_abs_pos[:n_cmp], axis=1
            )
            baseline_ate = float(np.sqrt(np.mean(bl_errors ** 2)))
            baseline_final = float(np.linalg.norm(
                baseline_traj[n_cmp - 1] - gt_abs_pos[n_cmp - 1]
            ))

        # --- (C) Naive Dead Reckoning (IMU 2중 적분) ---
        naive_traj = self._compute_naive_dead_reckoning()
        n_cmp_naive = min(len(naive_traj), len(gt_abs_pos))
        naive_errors = np.linalg.norm(
            naive_traj[:n_cmp_naive] - gt_abs_pos[:n_cmp_naive], axis=1
        )
        naive_ate = float(np.sqrt(np.mean(naive_errors ** 2)))
        naive_final = float(np.linalg.norm(
            naive_traj[n_cmp_naive - 1] - gt_abs_pos[n_cmp_naive - 1]
        ))

        results = {
            "pinn_traj": pinn_traj,
            "pinn_ate": pinn_ate,
            "pinn_final": pinn_final,
            "baseline_traj": baseline_traj,
            "baseline_ate": baseline_ate,
            "baseline_final": baseline_final,
            "naive_traj": naive_traj,
            "naive_ate": naive_ate,
            "naive_final": naive_final,
            "gt_traj": gt_abs_pos,
        }
        self.results["baselines"] = results
        return results

    def _compute_naive_dead_reckoning(self) -> np.ndarray:
        """순수 IMU 가속도 2중 적분으로 위치를 추정한다.

        가속도에서 중력(az -= 9.81)을 제거한 후,
        dt를 곱하여 속도 적분, 다시 dt를 곱하여 위치 적분한다.
        자이로스코프는 사용하지 않고 자세 변화 없이
        body frame = world frame으로 가정한다 (worst case baseline).
        """
        input_real = self._input_real  # (N, 7): wx, wy, wz, ax, ay, az, dt

        ax = input_real[:, 3].copy()
        ay = input_real[:, 4].copy()
        az = input_real[:, 5].copy() - 9.81  # 중력 제거
        dt = input_real[:, 6]

        N = len(input_real)

        # 초기값
        gt_abs_pos, _ = self._get_gt_trajectory()
        init_pos = gt_abs_pos[0] if len(gt_abs_pos) > 0 else np.zeros(3)

        positions = np.zeros((N + 1, 3))
        positions[0] = init_pos
        velocity = np.zeros(3)

        for i in range(N):
            # 속도 적분
            velocity[0] += ax[i] * dt[i]
            velocity[1] += ay[i] * dt[i]
            velocity[2] += az[i] * dt[i]
            # 위치 적분
            positions[i + 1] = positions[i] + velocity * dt[i]

        return positions

    # ========================================================
    # 5. 시각화
    # ========================================================

    def plot_all(self, history_path: str = None) -> None:
        """모든 시각화를 생성하고 저장한다.

        Args:
            history_path: training history JSON 파일 경로 (학습 곡선용)
        """
        # 결과가 없으면 먼저 계산
        if "stepwise" not in self.results:
            self.compute_stepwise_metrics()
        if "trajectory" not in self.results:
            self.compute_trajectory_metrics()
        if "physics" not in self.results:
            self.analyze_physics_violations()

        print("[시각화] 생성 시작...")
        self._plot_trajectory_2d()
        self._plot_trajectory_3d()
        self._plot_position_error_over_time()
        self._plot_orientation_error_over_time()
        self._plot_residuals()
        self._plot_residual_qq()
        self._plot_physics_violations()
        self._plot_stepwise_predictions()

        if "baselines" in self.results:
            self._plot_baseline_comparison_2d()

        if history_path and os.path.exists(history_path):
            self._plot_training_curves(history_path)

        print(f"[시각화] 모든 그래프 저장 완료: {self.save_dir}")

    def _fig_style(self):
        """Publication-quality 공통 스타일 설정."""
        plt.rcParams.update({
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.3,
        })

    def _plot_trajectory_2d(self):
        """2D 궤적 비교 (x-y 평면)."""
        self._fig_style()
        traj = self.results["trajectory"]
        pred_traj = traj["pred_trajectory"]
        gt_traj = traj["gt_trajectory"]
        gt_recon = traj["gt_reconstructed_traj"]

        fig, ax = plt.subplots(figsize=(10, 10))

        ax.plot(gt_traj[:, 0], gt_traj[:, 1],
                "k-", linewidth=1.5, label="GT (absolute)", alpha=0.8)
        ax.plot(gt_recon[:, 0], gt_recon[:, 1],
                "g--", linewidth=1.0, label="GT (reconstructed)", alpha=0.6)
        ax.plot(pred_traj[:, 0], pred_traj[:, 1],
                "r-", linewidth=1.0, label="PINN", alpha=0.8)

        # 시작/끝 마커
        ax.scatter(gt_traj[0, 0], gt_traj[0, 1],
                   c="green", s=120, zorder=5, marker="^", label="Start")
        ax.scatter(gt_traj[-1, 0], gt_traj[-1, 1],
                   c="blue", s=120, zorder=5, marker="s", label="End (GT)")
        n_cmp = min(len(pred_traj), len(gt_traj))
        ax.scatter(pred_traj[n_cmp-1, 0], pred_traj[n_cmp-1, 1],
                   c="red", s=120, zorder=5, marker="x",
                   label=f"End (PINN), err={traj['final_pos_error']:.3f}m")

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title("2D Trajectory Comparison (X-Y Plane)")
        ax.set_aspect("equal")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)

        fig.savefig(str(self.save_dir / "trajectory_2d.png"))
        plt.close(fig)
        print("  [OK] trajectory_2d.png")

    def _plot_trajectory_3d(self):
        """3D 궤적 비교."""
        self._fig_style()
        traj = self.results["trajectory"]
        pred_traj = traj["pred_trajectory"]
        gt_traj = traj["gt_trajectory"]

        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection="3d")

        ax.plot(gt_traj[:, 0], gt_traj[:, 1], gt_traj[:, 2],
                "k-", linewidth=1.0, label="GT", alpha=0.8)
        n_cmp = min(len(pred_traj), len(gt_traj))
        ax.plot(pred_traj[:n_cmp, 0], pred_traj[:n_cmp, 1],
                pred_traj[:n_cmp, 2],
                "r-", linewidth=1.0, label="PINN", alpha=0.8)

        ax.scatter(*gt_traj[0], c="green", s=100, marker="^", label="Start")
        ax.scatter(*gt_traj[-1], c="blue", s=100, marker="s", label="End (GT)")

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_title("3D Trajectory Comparison")
        ax.legend()

        fig.savefig(str(self.save_dir / "trajectory_3d.png"))
        plt.close(fig)
        print("  [OK] trajectory_3d.png")

    def _plot_position_error_over_time(self):
        """시간에 따른 위치 오차 변화."""
        self._fig_style()
        traj = self.results["trajectory"]
        pos_errors = traj["pos_errors_over_time"]

        # 시간축 생성
        if "t" in self.test_df.columns:
            t = self.test_df["t"].values
            t = t - t[0]  # 상대 시간
            t_axis = t[:len(pos_errors)]
            xlabel = "Time (s)"
        else:
            t_axis = np.arange(len(pos_errors))
            xlabel = "Step"

        fig, axes = plt.subplots(2, 1, figsize=(14, 8))

        # 상단: 위치 오차
        axes[0].plot(t_axis, pos_errors, "r-", linewidth=0.8, alpha=0.8)
        axes[0].fill_between(t_axis, 0, pos_errors, alpha=0.15, color="red")
        axes[0].set_ylabel("Position Error (m)")
        axes[0].set_title("Absolute Position Error Over Time")
        axes[0].axhline(y=traj["ate_pos"], color="blue",
                        linestyle="--", alpha=0.7,
                        label=f"ATE = {traj['ate_pos']:.4f} m")
        axes[0].legend()

        # 하단: 자세 오차
        rot_errors = traj["rot_errors_over_time"]
        t_rot = t_axis[:len(rot_errors)]
        axes[1].plot(t_rot, rot_errors, "b-", linewidth=0.8, alpha=0.8)
        axes[1].fill_between(t_rot, 0, rot_errors, alpha=0.15, color="blue")
        axes[1].set_xlabel(xlabel)
        axes[1].set_ylabel("Orientation Error (deg)")
        axes[1].set_title("Absolute Orientation Error Over Time")
        axes[1].axhline(y=traj["ate_rot"], color="red",
                        linestyle="--", alpha=0.7,
                        label=f"Mean = {traj['ate_rot']:.4f} deg")
        axes[1].legend()

        plt.tight_layout()
        fig.savefig(str(self.save_dir / "error_over_time.png"))
        plt.close(fig)
        print("  [OK] error_over_time.png")

    def _plot_orientation_error_over_time(self):
        """개별 쿼터니언 성분별 시간 오차."""
        self._fig_style()
        stepwise = self.results["stepwise"]
        residuals_q = stepwise["residuals_quat"]  # (N, 4)
        labels = ["dqx", "dqy", "dqz", "dqw"]

        fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
        for i in range(4):
            axes[i].plot(residuals_q[:, i], linewidth=0.5, alpha=0.7)
            axes[i].set_ylabel(f"{labels[i]} err")
            axes[i].axhline(y=0, color="k", linestyle="-", alpha=0.3)
        axes[-1].set_xlabel("Step")
        axes[0].set_title("Quaternion Component Residuals Over Time")
        plt.tight_layout()
        fig.savefig(str(self.save_dir / "quat_residuals_time.png"))
        plt.close(fig)
        print("  [OK] quat_residuals_time.png")

    def _plot_residuals(self):
        """잔차 분포 히스토그램."""
        self._fig_style()
        stepwise = self.results["stepwise"]
        res_pos = stepwise["residuals_pos"]   # (N, 3)
        res_quat = stepwise["residuals_quat"] # (N, 4)

        fig, axes = plt.subplots(2, 4, figsize=(18, 8))
        pos_labels = ["dx", "dy", "dz"]
        quat_labels = ["dqx", "dqy", "dqz", "dqw"]

        for i in range(3):
            axes[0, i].hist(res_pos[:, i], bins=100, alpha=0.7,
                            edgecolor="k", density=True)
            axes[0, i].set_title(f"Residual: {pos_labels[i]}")
            axes[0, i].axvline(0, color="red", linestyle="--", alpha=0.5)
            # 정규분포 오버레이
            mu, sigma = np.mean(res_pos[:, i]), np.std(res_pos[:, i])
            x = np.linspace(mu - 4*sigma, mu + 4*sigma, 200)
            axes[0, i].plot(x, (1/(sigma * np.sqrt(2*np.pi))) *
                            np.exp(-0.5*((x-mu)/sigma)**2),
                            "r-", linewidth=1.5, alpha=0.7)

        axes[0, 3].axis("off")

        for i in range(4):
            axes[1, i].hist(res_quat[:, i], bins=100, alpha=0.7,
                            edgecolor="k", density=True)
            axes[1, i].set_title(f"Residual: {quat_labels[i]}")
            axes[1, i].axvline(0, color="red", linestyle="--", alpha=0.5)

        plt.suptitle("Residual Distributions (Predicted - GT)", fontsize=14)
        plt.tight_layout()
        fig.savefig(str(self.save_dir / "residual_histograms.png"))
        plt.close(fig)
        print("  [OK] residual_histograms.png")

    def _plot_residual_qq(self):
        """Q-Q Plot (잔차 정규성 검증)."""
        self._fig_style()
        stepwise = self.results["stepwise"]
        res_pos = stepwise["residuals_pos"]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        labels = ["dx", "dy", "dz"]

        for i in range(3):
            data = np.sort(res_pos[:, i])
            n = len(data)
            theoretical = np.array([
                self._norm_ppf((k - 0.5) / n) for k in range(1, n + 1)
            ])
            # 표준화
            mu, sigma = np.mean(data), np.std(data)
            standardized = (data - mu) / (sigma + 1e-10)

            axes[i].scatter(theoretical, standardized, s=1, alpha=0.3)
            lim = max(abs(theoretical.min()), abs(theoretical.max()))
            axes[i].plot([-lim, lim], [-lim, lim], "r-", linewidth=1)
            axes[i].set_xlabel("Theoretical Quantiles")
            axes[i].set_ylabel("Sample Quantiles")
            axes[i].set_title(f"Q-Q Plot: {labels[i]}")
            axes[i].set_aspect("equal")

        plt.tight_layout()
        fig.savefig(str(self.save_dir / "residual_qq.png"))
        plt.close(fig)
        print("  [OK] residual_qq.png")

    @staticmethod
    def _norm_ppf(p: float) -> float:
        """표준 정규분포의 분위수 함수 (scipy 없이)."""
        # Beasley-Springer-Moro 알고리즘 근사
        a = [0, -3.969683028665376e+01, 2.209460984245205e+02,
             -2.759285104469687e+02, 1.383577518672690e+02,
             -3.066479806614716e+01, 2.506628277459239e+00]
        b = [0, -5.447609879822406e+01, 1.615858368580409e+02,
             -1.556989798598866e+02, 6.680131188771972e+01,
             -1.328068155288572e+01]
        c = [0, -7.784894002430293e-03, -3.223964580411365e-01,
             -2.400758277161838e+00, -2.549732539343734e+00,
             4.374664141464968e+00, 2.938163982698783e+00]
        d = [0, 7.784695709041462e-03, 3.224671290700398e-01,
             2.445134137142996e+00, 3.754408661907416e+00]

        p_low = 0.02425
        p_high = 1 - p_low

        if p < p_low:
            q = math.sqrt(-2 * math.log(p))
            return (((((c[1]*q + c[2])*q + c[3])*q + c[4])*q + c[5])*q + c[6]) / \
                   ((((d[1]*q + d[2])*q + d[3])*q + d[4])*q + 1)
        elif p <= p_high:
            q = p - 0.5
            r = q * q
            return (((((a[1]*r + a[2])*r + a[3])*r + a[4])*r + a[5])*r + a[6]) * q / \
                   (((((b[1]*r + b[2])*r + b[3])*r + b[4])*r + b[5])*r + 1)
        else:
            q = math.sqrt(-2 * math.log(1 - p))
            return -(((((c[1]*q + c[2])*q + c[3])*q + c[4])*q + c[5])*q + c[6]) / \
                    ((((d[1]*q + d[2])*q + d[3])*q + d[4])*q + 1)

    def _plot_physics_violations(self):
        """Physics constraint 위반 시각화."""
        self._fig_style()
        physics = self.results["physics"]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # (0,0) Non-holonomic 위반 크기 (시간)
        axes[0, 0].plot(physics["nh_violations_y"], linewidth=0.5,
                        alpha=0.7, label="v_y (lateral)")
        axes[0, 0].plot(physics["nh_violations_z"], linewidth=0.5,
                        alpha=0.7, label="v_z (vertical)")
        axes[0, 0].set_title(f"Non-Holonomic Violations "
                             f"(rate: {physics['nh_violation_rate']:.2%})")
        axes[0, 0].set_ylabel("Magnitude (m)")
        axes[0, 0].legend()

        # (0,1) NH 위반 히스토그램
        axes[0, 1].hist(physics["nh_violations_y"], bins=100,
                        alpha=0.6, label="v_y", density=True)
        axes[0, 1].hist(physics["nh_violations_z"], bins=100,
                        alpha=0.6, label="v_z", density=True)
        axes[0, 1].set_title("NH Violation Distribution")
        axes[0, 1].set_xlabel("Violation Magnitude (m)")
        axes[0, 1].legend()

        # (1,0) Quaternion norm 분포
        axes[1, 0].hist(physics["quat_norms"], bins=100,
                        alpha=0.7, edgecolor="k")
        axes[1, 0].axvline(1.0, color="red", linestyle="--",
                           label="Unit norm (1.0)")
        axes[1, 0].set_title(
            f"Quaternion Norm Distribution "
            f"(dev: {physics['quat_norm_deviation_mean']:.6f})"
        )
        axes[1, 0].set_xlabel("||dq||")
        axes[1, 0].legend()

        # (1,1) 위반 요약 바 차트
        categories = ["NH", "Magnitude", "Quat Norm\n(dev > 0.01)"]
        values = [
            physics["nh_violation_rate"] * 100,
            physics["mag_violation_rate"] * 100,
            float(np.mean(np.abs(physics["quat_norms"] - 1.0) > 0.01)) * 100,
        ]
        colors = ["#e74c3c", "#f39c12", "#3498db"]
        bars = axes[1, 1].bar(categories, values, color=colors, alpha=0.8,
                              edgecolor="k")
        axes[1, 1].set_ylabel("Violation Rate (%)")
        axes[1, 1].set_title("Physics Violation Summary")
        for bar, val in zip(bars, values):
            axes[1, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                            f"{val:.1f}%", ha="center", va="bottom", fontsize=11)

        plt.suptitle("Physics Constraint Violation Analysis", fontsize=14)
        plt.tight_layout()
        fig.savefig(str(self.save_dir / "physics_violations.png"))
        plt.close(fig)
        print("  [OK] physics_violations.png")

    def _plot_stepwise_predictions(self):
        """Step-wise 예측 vs GT 산점도."""
        self._fig_style()
        pred = self._pred_real
        gt = self._gt_real

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        labels_pos = ["dx", "dy", "dz"]
        corr_pos = self.results["stepwise"]["correlation_pos"]

        for i in range(3):
            axes[0, i].scatter(gt[:, i], pred[:, i], s=1, alpha=0.2)
            lim = max(abs(gt[:, i]).max(), abs(pred[:, i]).max()) * 1.1
            axes[0, i].plot([-lim, lim], [-lim, lim], "r-", linewidth=1)
            axes[0, i].set_xlabel(f"GT {labels_pos[i]}")
            axes[0, i].set_ylabel(f"Pred {labels_pos[i]}")
            axes[0, i].set_title(
                f"{labels_pos[i]} (r = {corr_pos[i]:.4f})"
            )
            axes[0, i].set_aspect("equal")

        labels_q = ["dqx", "dqy", "dqz"]
        corr_q = self.results["stepwise"]["correlation_quat"]

        for i in range(3):
            axes[1, i].scatter(gt[:, 3+i], pred[:, 3+i], s=1, alpha=0.2)
            lim = max(abs(gt[:, 3+i]).max(), abs(pred[:, 3+i]).max()) * 1.1
            axes[1, i].plot([-lim, lim], [-lim, lim], "r-", linewidth=1)
            axes[1, i].set_xlabel(f"GT {labels_q[i]}")
            axes[1, i].set_ylabel(f"Pred {labels_q[i]}")
            axes[1, i].set_title(
                f"{labels_q[i]} (r = {corr_q[i]:.4f})"
            )
            axes[1, i].set_aspect("equal")

        plt.suptitle("Step-wise Prediction vs Ground Truth", fontsize=14)
        plt.tight_layout()
        fig.savefig(str(self.save_dir / "stepwise_scatter.png"))
        plt.close(fig)
        print("  [OK] stepwise_scatter.png")

    def _plot_baseline_comparison_2d(self):
        """Baseline 비교 2D 궤적."""
        self._fig_style()
        bl = self.results["baselines"]

        fig, ax = plt.subplots(figsize=(10, 10))

        gt = bl["gt_traj"]
        ax.plot(gt[:, 0], gt[:, 1], "k-", linewidth=1.5,
                label="GT", alpha=0.9)

        pinn = bl["pinn_traj"]
        n_cmp = min(len(pinn), len(gt))
        ax.plot(pinn[:n_cmp, 0], pinn[:n_cmp, 1], "r-", linewidth=1.0,
                label=f"PINN (ATE={bl['pinn_ate']:.3f}m)", alpha=0.8)

        if bl["baseline_traj"] is not None:
            btraj = bl["baseline_traj"]
            n_b = min(len(btraj), len(gt))
            ax.plot(btraj[:n_b, 0], btraj[:n_b, 1], "b--", linewidth=1.0,
                    label=f"Linear (ATE={bl['baseline_ate']:.3f}m)", alpha=0.7)

        naive = bl["naive_traj"]
        n_n = min(len(naive), len(gt))
        # naive는 발산할 수 있으므로 범위 제한
        ax.plot(naive[:n_n, 0], naive[:n_n, 1], "g:", linewidth=1.0,
                label=f"Naive DR (ATE={bl['naive_ate']:.3f}m)", alpha=0.6)

        ax.scatter(gt[0, 0], gt[0, 1], c="green", s=120,
                   marker="^", zorder=5, label="Start")

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title("Trajectory Comparison: PINN vs Baselines")
        ax.set_aspect("equal")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)

        fig.savefig(str(self.save_dir / "baseline_comparison_2d.png"))
        plt.close(fig)
        print("  [OK] baseline_comparison_2d.png")

    def _plot_training_curves(self, history_path: str):
        """학습 곡선 시각화 (history.json 활용)."""
        self._fig_style()
        with open(history_path, "r") as f:
            history = json.load(f)

        epochs = range(1, len(history["train_loss"]) + 1)

        fig, axes = plt.subplots(2, 3, figsize=(20, 10))

        # Total Loss
        axes[0, 0].plot(epochs, history["train_loss"], label="Train", alpha=0.8)
        axes[0, 0].plot(epochs, history["val_loss"], label="Val", alpha=0.8)
        axes[0, 0].set_title("Total Loss")
        axes[0, 0].set_yscale("log")
        axes[0, 0].legend()

        # Data Loss
        axes[0, 1].plot(epochs, history["train_data_loss"], label="Train", alpha=0.8)
        axes[0, 1].plot(epochs, history["val_data_loss"], label="Val", alpha=0.8)
        axes[0, 1].set_title("Data Loss")
        axes[0, 1].set_yscale("log")
        axes[0, 1].legend()

        # Pos / Quat MSE
        axes[0, 2].plot(epochs, history["val_pos_mse"], label="Pos MSE", alpha=0.8)
        axes[0, 2].plot(epochs, history["val_quat_mse"], label="Quat MSE", alpha=0.8)
        axes[0, 2].set_title("Validation Component MSE")
        axes[0, 2].set_yscale("log")
        axes[0, 2].legend()

        # Physics Losses
        axes[1, 0].plot(epochs, history["val_nh_loss"], label="NH", alpha=0.8)
        axes[1, 0].plot(epochs, history["val_mag_loss"], label="Mag", alpha=0.8)
        axes[1, 0].plot(epochs, history["val_quat_loss"], label="Quat Norm", alpha=0.8)
        axes[1, 0].set_title("Validation Physics Losses")
        axes[1, 0].set_yscale("log")
        axes[1, 0].legend()

        # Learning Rate
        axes[1, 1].plot(epochs, history["learning_rates"], color="green", alpha=0.8)
        axes[1, 1].set_title("Learning Rate")
        axes[1, 1].set_yscale("log")

        # Lambda Schedule
        axes[1, 2].plot(epochs, history["lambda_nh_history"],
                        label="lambda_nh", alpha=0.8)
        axes[1, 2].plot(epochs, history["lambda_mag_history"],
                        label="lambda_mag", alpha=0.8)
        axes[1, 2].plot(epochs, history["lambda_quat_history"],
                        label="lambda_quat", alpha=0.8)
        axes[1, 2].set_title("Physics Lambda Schedule")
        axes[1, 2].legend()

        for ax_row in axes:
            for ax in ax_row:
                ax.grid(True, alpha=0.3)
                ax.set_xlabel("Epoch")

        plt.suptitle("Training Curves", fontsize=14, fontweight="bold")
        plt.tight_layout()
        fig.savefig(str(self.save_dir / "training_curves.png"))
        plt.close(fig)
        print("  [OK] training_curves.png")

    # ========================================================
    # 6. 보고서 생성
    # ========================================================

    def generate_report(self) -> str:
        """텍스트 기반 결과 요약을 생성한다.

        Returns:
            보고서 문자열
        """
        # 결과가 없으면 먼저 계산
        if "stepwise" not in self.results:
            self.compute_stepwise_metrics()
        if "trajectory" not in self.results:
            self.compute_trajectory_metrics()
        if "physics" not in self.results:
            self.analyze_physics_violations()

        s = self.results["stepwise"]
        t = self.results["trajectory"]
        p = self.results["physics"]

        lines = []
        lines.append("=" * 70)
        lines.append("PINN IMU Dead Reckoning -- Evaluation Report")
        lines.append("=" * 70)

        lines.append("\n--- 1. Step-wise Metrics ---")
        lines.append(f"  Position RMSE (total): {s['pos_rmse_total']:.6f} m")
        for i, label in enumerate(["dx", "dy", "dz"]):
            lines.append(f"    {label} RMSE: {s['pos_rmse_xyz'][i]:.6f} m")
        lines.append(f"  Angular Error: "
                     f"mean={s['angular_error_mean']:.4f} deg, "
                     f"std={s['angular_error_std']:.4f}, "
                     f"median={s['angular_error_median']:.4f}, "
                     f"p95={s['angular_error_p95']:.4f}")
        lines.append(f"  Correlation (pos): "
                     f"dx={s['correlation_pos'][0]:.4f}, "
                     f"dy={s['correlation_pos'][1]:.4f}, "
                     f"dz={s['correlation_pos'][2]:.4f}")
        lines.append(f"  Correlation (quat): "
                     f"dqx={s['correlation_quat'][0]:.4f}, "
                     f"dqy={s['correlation_quat'][1]:.4f}, "
                     f"dqz={s['correlation_quat'][2]:.4f}, "
                     f"dqw={s['correlation_quat'][3]:.4f}")

        lines.append("\n--- 2. Trajectory Metrics ---")
        lines.append(f"  ATE (position):    {t['ate_pos']:.4f} m")
        lines.append(f"  ATE (rotation):    {t['ate_rot']:.4f} deg")
        lines.append(f"  RTE (position):    {t['rte_pos_mean']:.4f} +/- "
                     f"{t['rte_pos_std']:.4f} m")
        lines.append(f"  RTE (rotation):    {t['rte_rot_mean']:.4f} +/- "
                     f"{t['rte_rot_std']:.4f} deg")
        lines.append(f"  Final Pos Error:   {t['final_pos_error']:.4f} m")
        lines.append(f"  Drift Rate:        {t['drift_rate_m_per_s']:.4f} m/s")
        lines.append(f"  Drift (%path):     {t['drift_pct']:.2f}%")
        lines.append(f"  Total Time:        {t['total_time_s']:.2f} s")
        lines.append(f"  GT Path Length:    {t['gt_path_length_m']:.2f} m")

        lines.append("\n--- 3. Physics Violations ---")
        lines.append(f"  Non-holonomic violation rate: "
                     f"{p['nh_violation_rate']:.2%}")
        lines.append(f"    v_y: mean={p['nh_violations_y_mean']:.6f} m, "
                     f"max={p['nh_violations_y_max']:.6f} m")
        lines.append(f"    v_z: mean={p['nh_violations_z_mean']:.6f} m, "
                     f"max={p['nh_violations_z_max']:.6f} m")
        lines.append(f"  Magnitude violation rate: "
                     f"{p['mag_violation_rate']:.2%}")
        lines.append(f"    Pos violations: {p['pos_violation_count']}")
        lines.append(f"    Quat violations: {p['quat_violation_count']}")
        lines.append(f"  Quaternion norm: mean={p['quat_norm_mean']:.6f}, "
                     f"std={p['quat_norm_std']:.6f}")
        lines.append(f"    Mean deviation from 1.0: "
                     f"{p['quat_norm_deviation_mean']:.6f}")
        lines.append(f"    Max deviation from 1.0: "
                     f"{p['quat_norm_deviation_max']:.6f}")

        if "baselines" in self.results:
            bl = self.results["baselines"]
            lines.append("\n--- 4. Baseline Comparison ---")
            lines.append(f"  {'Method':<20} {'ATE (m)':<12} {'Final Err (m)':<15}")
            lines.append(f"  {'-'*47}")
            lines.append(f"  {'PINN':<20} {bl['pinn_ate']:<12.4f} "
                         f"{bl['pinn_final']:<15.4f}")
            if bl["baseline_ate"] is not None:
                lines.append(f"  {'Linear Baseline':<20} {bl['baseline_ate']:<12.4f} "
                             f"{bl['baseline_final']:<15.4f}")
            lines.append(f"  {'Naive DR (IMU int.)':<20} {bl['naive_ate']:<12.4f} "
                         f"{bl['naive_final']:<15.4f}")

        lines.append("\n" + "=" * 70)

        report = "\n".join(lines)
        print(report)

        # 파일로 저장
        report_path = self.save_dir / "evaluation_summary.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n[보고서] 저장됨: {report_path}")

        return report

    # ========================================================
    # 7. 추론 시간 / 배포 준비도
    # ========================================================

    def measure_inference_speed(
        self,
        n_warmup: int = 10,
        n_runs: int = 100,
        batch_size: int = 256,
    ) -> Dict:
        """추론 속도를 측정한다.

        Returns:
            dict: model_size_mb, inference_time_ms, throughput_per_sec
        """
        # 모델 크기
        param_size = sum(
            p.numel() * p.element_size() for p in self.model.parameters()
        )
        buffer_size = sum(
            b.numel() * b.element_size() for b in self.model.buffers()
        )
        model_size_mb = (param_size + buffer_size) / (1024 ** 2)
        n_params = sum(p.numel() for p in self.model.parameters()
                       if p.requires_grad)

        # 추론 시간 측정
        dummy_input = torch.randn(batch_size, 7, device=self.device)

        # Warmup
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = self.model(dummy_input)

        # 동기화
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        times = []
        with torch.no_grad():
            for _ in range(n_runs):
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = self.model(dummy_input)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1000)  # ms

        avg_time = float(np.mean(times))
        std_time = float(np.std(times))
        throughput = batch_size / (avg_time / 1000.0)

        results = {
            "model_size_mb": model_size_mb,
            "n_parameters": n_params,
            "batch_size": batch_size,
            "inference_time_ms": avg_time,
            "inference_time_std_ms": std_time,
            "throughput_per_sec": throughput,
            "device": str(self.device),
        }
        self.results["deployment"] = results

        print(f"\n[배포 준비도]")
        print(f"  모델 크기: {model_size_mb:.2f} MB")
        print(f"  파라미터 수: {n_params:,}")
        print(f"  추론 시간 (batch={batch_size}): "
              f"{avg_time:.2f} +/- {std_time:.2f} ms")
        print(f"  처리량: {throughput:.0f} samples/sec")
        print(f"  디바이스: {self.device}")

        return results


# ============================================================
# 2. main() -- Colab 실행 엔트리포인트
# ============================================================

def main(
    checkpoint_path: str = "./checkpoints/pinn_imu_v1/best_model.pt",
    history_path: str = "./checkpoints/pinn_imu_v1/history.json",
    config_path: str = "./checkpoints/pinn_imu_v1/config.json",
    save_dir: str = "./evaluation_results",
    baseline_checkpoint: str = None,
):
    """학습된 모델을 로드하고 전체 평가를 수행한다.

    Colab에서의 실행 순서:
      1. data_pipeline.py로 데이터 전처리
      2. train.py로 모델 학습
      3. 이 함수로 평가 수행

    Args:
        checkpoint_path: PINN 모델 체크포인트 경로
        history_path: 학습 히스토리 JSON 경로
        config_path: TrainingConfig JSON 경로
        save_dir: 평가 결과 저장 경로
        baseline_checkpoint: BaselineModel 체크포인트 경로 (optional)
    """
    import sys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[평가] 디바이스: {device}")

    # --- 1. 데이터 로딩 ---
    print("\n>>> Step 1: 데이터 로딩 및 전처리")
    from data_pipeline import load_csv_colab, run_pipeline

    imu_df, odom_df = load_csv_colab()
    pipeline_result = run_pipeline(
        imu_df, odom_df,
        batch_size=256,
        run_eda_flag=False,
    )

    test_loader = pipeline_result["test_loader"]
    test_df = pipeline_result["test_df"]
    scaler_x = pipeline_result["scaler_x"]
    scaler_y = pipeline_result["scaler_y"]

    # --- 2. 모델 로딩 ---
    print("\n>>> Step 2: 모델 로딩")
    from model import create_model, BaselineModel
    from train import TrainingConfig

    # Config 로드
    if os.path.exists(config_path):
        config = TrainingConfig.load(config_path)
        print(f"  Config 로드: {config_path}")
    else:
        config = TrainingConfig()
        print("  [WARNING] Config 파일 없음. 기본값 사용.")

    # PINN 모델 로드
    model = create_model(
        model_type=config.model_type,
        hidden_dim=config.hidden_dim,
        n_residual_blocks=config.num_blocks,
        dropout=config.dropout,
        device=str(device),
    )

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"  PINN 모델 로드: {checkpoint_path}")
        print(f"  Best epoch: {checkpoint.get('epoch', '?')}, "
              f"Val loss: {checkpoint.get('val_loss', '?')}")
    else:
        print(f"  [ERROR] 체크포인트 없음: {checkpoint_path}")
        print("  학습을 먼저 수행하세요 (train.py)")
        return None

    # Baseline 모델 로드 (있으면)
    baseline_model = None
    if baseline_checkpoint and os.path.exists(baseline_checkpoint):
        baseline_model = BaselineModel(input_dim=7, output_dim=7).to(device)
        bl_ckpt = torch.load(
            baseline_checkpoint, map_location=device, weights_only=False
        )
        baseline_model.load_state_dict(bl_ckpt["model_state_dict"])
        print(f"  Baseline 모델 로드: {baseline_checkpoint}")
    else:
        # Baseline 없으면 학습되지 않은 Linear 모델로 비교
        # (의미 있는 비교를 위해 간단 학습 수행)
        print("  [INFO] Baseline 체크포인트 없음. "
              "미학습 Linear 모델을 baseline으로 사용합니다.")
        baseline_model = BaselineModel(input_dim=7, output_dim=7).to(device)

        # 간단 학습 (20 에폭)
        print("  [INFO] Baseline 빠른 학습 시작 (20 epochs)...")
        train_loader = pipeline_result["train_loader"]
        bl_optimizer = torch.optim.Adam(baseline_model.parameters(), lr=1e-3)

        baseline_model.train()
        for epoch in range(20):
            total_loss = 0
            n_batches = 0
            for x_b, y_b in train_loader:
                x_b, y_b = x_b.to(device), y_b.to(device)
                bl_optimizer.zero_grad()
                pred = baseline_model(x_b)
                loss = nn.functional.mse_loss(pred, y_b)
                loss.backward()
                bl_optimizer.step()
                total_loss += loss.item()
                n_batches += 1
            if (epoch + 1) % 5 == 0:
                print(f"    Baseline epoch {epoch+1}/20: "
                      f"loss={total_loss/n_batches:.6f}")

        baseline_model.eval()
        print("  [INFO] Baseline 학습 완료.")

    # --- 3. 평가 수행 ---
    print("\n>>> Step 3: 평가 수행")
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        test_df=test_df,
        scaler_x=scaler_x,
        scaler_y=scaler_y,
        device=device,
        save_dir=save_dir,
    )

    print("\n  [1/6] Step-wise 메트릭 계산...")
    evaluator.compute_stepwise_metrics()

    print("  [2/6] 궤적 복원 및 메트릭 계산...")
    evaluator.compute_trajectory_metrics()

    print("  [3/6] Physics 위반 분석...")
    evaluator.analyze_physics_violations(
        max_speed=config.max_speed,
        max_omega=config.max_omega,
        dt_nominal=config.dt_nominal,
    )

    print("  [4/6] Baseline 비교...")
    evaluator.compare_baselines(baseline_model=baseline_model)

    print("  [5/6] 추론 속도 측정...")
    evaluator.measure_inference_speed(batch_size=config.batch_size)

    print("\n  [6/6] 시각화 생성...")
    evaluator.plot_all(
        history_path=history_path if os.path.exists(history_path) else None
    )

    # --- 4. 보고서 ---
    print("\n>>> Step 4: 보고서 생성")
    evaluator.generate_report()

    print("\n" + "=" * 70)
    print("평가 완료!")
    print(f"  결과 저장 경로: {save_dir}")
    print("=" * 70)

    return evaluator


if __name__ == "__main__":
    main()
