"""
PINN 기반 IMU 관성항법 실험 -- 데이터 전처리 파이프라인
=======================================================
Google Colab 환경에서 실행.
CSV 파일(IMU_raw.csv, Odom.csv)을 업로드하여 사용.

파이프라인 순서:
  1. CSV 로딩 (Colab 파일 업로드)
  2. EDA (기초 통계, 분포, 상관관계)
  3. 타임스탬프 동기화 (Odom -> IMU 시간축 보간)
  4. 상대값 변환 (절대 위치/자세 -> 변화량)
  5. ZUPT 필터링 (정지 구간 제거)
  6. 이상치 클리핑
  7. 시계열 기반 Train/Val/Test 분할
  8. 정규화 (train-only fit)
  9. PyTorch Dataset / DataLoader
  10. 시각화
"""

# ============================================================
# 0. 의존성 설치 및 임포트
# ============================================================
# !pip install torch  # Colab에는 이미 설치되어 있음

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.interpolate import interp1d
from dataclasses import dataclass
from typing import Tuple, Dict, Optional

import torch
from torch.utils.data import Dataset, DataLoader

# 재현성을 위한 시드 고정
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# ============================================================
# 1. CSV 로딩
# ============================================================

def load_csv_colab() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Google Colab 파일 업로드 UI를 통해 CSV 2개를 로딩한다.

    Returns:
        (imu_df, odom_df): IMU_raw 와 Odom DataFrame
    """
    try:
        from google.colab import files
        print("=== IMU_raw.csv 업로드 ===")
        uploaded = files.upload()
        imu_filename = [k for k in uploaded.keys() if "imu" in k.lower() or "IMU" in k][0]
        imu_df = pd.read_csv(imu_filename)

        print("\n=== Odom.csv 업로드 ===")
        uploaded = files.upload()
        odom_filename = [k for k in uploaded.keys() if "odom" in k.lower() or "Odom" in k][0]
        odom_df = pd.read_csv(odom_filename)
    except ImportError:
        # 로컬 환경 폴백
        print("[INFO] Colab 환경이 아닙니다. 로컬 경로에서 로딩합니다.")
        imu_df = pd.read_csv("IMU_raw.csv")
        odom_df = pd.read_csv("Odom.csv")

    print(f"\nIMU shape: {imu_df.shape}")
    print(f"Odom shape: {odom_df.shape}")
    return imu_df, odom_df


def load_csv_from_path(imu_path: str, odom_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """경로를 직접 지정하여 CSV를 로딩한다 (로컬/Colab 모두 사용 가능)."""
    imu_df = pd.read_csv(imu_path)
    odom_df = pd.read_csv(odom_path)
    print(f"IMU shape: {imu_df.shape}")
    print(f"Odom shape: {odom_df.shape}")
    return imu_df, odom_df


# ============================================================
# 2. EDA (탐색적 데이터 분석)
# ============================================================

def run_eda(imu_df: pd.DataFrame, odom_df: pd.DataFrame) -> None:
    """기초 통계, 분포, 상관관계를 출력하고 시각화한다."""

    print("=" * 60)
    print("IMU_raw 기초 통계")
    print("=" * 60)
    print(imu_df.describe())
    print(f"\n결측치:\n{imu_df.isnull().sum()}")

    print("\n" + "=" * 60)
    print("Odom 기초 통계")
    print("=" * 60)
    print(odom_df.describe())
    print(f"\n결측치:\n{odom_df.isnull().sum()}")

    # --- 시간축 확인 ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(imu_df["t"].values, label="IMU t")
    axes[0].set_title("IMU Timestamp")
    axes[0].set_xlabel("Index")
    axes[0].set_ylabel("t (s)")

    axes[1].plot(odom_df["t"].values, label="Odom t", color="orange")
    axes[1].set_title("Odom Timestamp")
    axes[1].set_xlabel("Index")
    axes[1].set_ylabel("t (s)")
    plt.tight_layout()
    plt.show()

    # --- dt 분포 ---
    if "dt" in imu_df.columns:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.hist(imu_df["dt"].values, bins=100, edgecolor="k", alpha=0.7)
        ax.set_title("IMU dt Distribution")
        ax.set_xlabel("dt (s)")
        ax.set_ylabel("Count")
        plt.tight_layout()
        plt.show()

    # --- IMU 각속도/가속도 분포 ---
    imu_sensor_cols = ["wx", "wy", "wz", "ax", "ay", "az"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for i, col in enumerate(imu_sensor_cols):
        r, c = divmod(i, 3)
        axes[r, c].hist(imu_df[col].values, bins=100, edgecolor="k", alpha=0.7)
        axes[r, c].set_title(f"{col} Distribution")
    plt.suptitle("IMU Sensor Distributions", fontsize=14)
    plt.tight_layout()
    plt.show()

    # --- IMU 시계열 플롯 ---
    fig, axes = plt.subplots(2, 1, figsize=(15, 8))
    for col in ["wx", "wy", "wz"]:
        axes[0].plot(imu_df["t"].values, imu_df[col].values, label=col, alpha=0.7)
    axes[0].set_title("Angular Velocity over Time")
    axes[0].set_ylabel("rad/s")
    axes[0].legend()

    for col in ["ax", "ay", "az"]:
        axes[1].plot(imu_df["t"].values, imu_df[col].values, label=col, alpha=0.7)
    axes[1].set_title("Linear Acceleration over Time")
    axes[1].set_xlabel("t (s)")
    axes[1].set_ylabel("m/s^2")
    axes[1].legend()
    plt.tight_layout()
    plt.show()

    # --- Odom 궤적 (2D) ---
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(odom_df["x"].values, odom_df["y"].values, linewidth=0.5)
    ax.scatter(odom_df["x"].values[0], odom_df["y"].values[0],
               c="green", s=100, zorder=5, label="Start")
    ax.scatter(odom_df["x"].values[-1], odom_df["y"].values[-1],
               c="red", s=100, zorder=5, label="End")
    ax.set_title("Odom 2D Trajectory (Ground Truth)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # --- 상관관계 히트맵 (IMU) ---
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = imu_df[imu_sensor_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("IMU Sensor Correlation")
    plt.tight_layout()
    plt.show()


# ============================================================
# 3. 쿼터니언 연산 유틸리티
# ============================================================

def quat_inverse(q: np.ndarray) -> np.ndarray:
    """쿼터니언의 역(conjugate/inverse)을 계산한다.

    단위 쿼터니언 가정: q^{-1} = q* = (-qx, -qy, -qz, qw)

    Args:
        q: shape (..., 4) -- [qx, qy, qz, qw]

    Returns:
        q_inv: shape (..., 4)
    """
    q_inv = q.copy()
    q_inv[..., :3] *= -1  # 벡터 부분 부호 반전
    return q_inv


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """두 쿼터니언의 곱을 계산한다. q1 * q2 (Hamilton convention).

    Args:
        q1, q2: shape (..., 4) -- [qx, qy, qz, qw]

    Returns:
        q_out: shape (..., 4) -- [qx, qy, qz, qw]
    """
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]

    qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2

    return np.stack([qx, qy, qz, qw], axis=-1)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """쿼터니언을 단위 쿼터니언으로 정규화한다."""
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    norm = np.where(norm < 1e-10, 1.0, norm)
    return q / norm


# ============================================================
# 4. 타임스탬프 동기화
# ============================================================

def synchronize_timestamps(
    imu_df: pd.DataFrame,
    odom_df: pd.DataFrame,
    method: str = "linear",
) -> pd.DataFrame:
    """Odom 데이터를 IMU 타임스탬프에 맞춰 보간하여 동기화한다.

    Args:
        imu_df: IMU DataFrame (t, dt, wx, wy, wz, ax, ay, az)
        odom_df: Odom DataFrame (t, x, y, z, qx, qy, qz, qw)
        method: 보간 방법 ('linear', 'cubic', 'nearest')

    Returns:
        merged_df: IMU 시간축에 동기화된 통합 DataFrame
    """
    imu_t = imu_df["t"].values
    odom_t = odom_df["t"].values

    # Odom 시간 범위 내의 IMU 데이터만 사용
    t_min = max(imu_t.min(), odom_t.min())
    t_max = min(imu_t.max(), odom_t.max())

    mask_imu = (imu_t >= t_min) & (imu_t <= t_max)
    imu_filtered = imu_df[mask_imu].copy().reset_index(drop=True)
    imu_t_filtered = imu_filtered["t"].values

    print(f"[동기화] 시간 범위: [{t_min:.4f}, {t_max:.4f}] s")
    print(f"[동기화] IMU 샘플: {len(imu_df)} -> {len(imu_filtered)} (범위 내)")

    # Odom 각 열을 IMU 시간축에 보간
    odom_cols = ["x", "y", "z", "qx", "qy", "qz", "qw"]
    interp_data = {}
    for col in odom_cols:
        f_interp = interp1d(odom_t, odom_df[col].values, kind=method,
                            fill_value="extrapolate")
        interp_data[col] = f_interp(imu_t_filtered)

    # 보간된 쿼터니언 정규화 (보간 시 단위 쿼터니언 성질 깨질 수 있음)
    q_interp = np.stack([interp_data["qx"], interp_data["qy"],
                         interp_data["qz"], interp_data["qw"]], axis=-1)
    q_interp = quat_normalize(q_interp)
    interp_data["qx"] = q_interp[:, 0]
    interp_data["qy"] = q_interp[:, 1]
    interp_data["qz"] = q_interp[:, 2]
    interp_data["qw"] = q_interp[:, 3]

    # 통합 DataFrame 생성
    merged_df = imu_filtered.copy()
    for col in odom_cols:
        merged_df[col] = interp_data[col]

    print(f"[동기화] 최종 통합 데이터: {merged_df.shape}")
    return merged_df


# ============================================================
# 5. 상대값 변환
# ============================================================

def compute_relative_values(merged_df: pd.DataFrame) -> pd.DataFrame:
    """절대 위치/자세를 상대 변화량으로 변환한다.

    - 위치: dx = x[i] - x[i-1], dy, dz 동일
    - 자세: dq = q[i-1]^{-1} * q[i]  (상대 회전 쿼터니언)

    Args:
        merged_df: 동기화된 DataFrame

    Returns:
        rel_df: 상대값이 추가된 DataFrame (첫 행 제거됨)
    """
    # 위치 차분
    merged_df["dx"] = merged_df["x"].diff()
    merged_df["dy"] = merged_df["y"].diff()
    merged_df["dz"] = merged_df["z"].diff()

    # 쿼터니언 상대 변환: dq = q_prev^{-1} * q_curr
    q_all = merged_df[["qx", "qy", "qz", "qw"]].values  # (N, 4)
    q_prev = q_all[:-1]  # (N-1, 4)
    q_curr = q_all[1:]   # (N-1, 4)

    q_prev_inv = quat_inverse(q_prev)
    dq = quat_multiply(q_prev_inv, q_curr)
    dq = quat_normalize(dq)

    # dq를 DataFrame에 삽입 (첫 행은 NaN)
    dq_padded = np.full((len(merged_df), 4), np.nan)
    dq_padded[1:] = dq
    merged_df["dqx"] = dq_padded[:, 0]
    merged_df["dqy"] = dq_padded[:, 1]
    merged_df["dqz"] = dq_padded[:, 2]
    merged_df["dqw"] = dq_padded[:, 3]

    # 첫 행 제거 (diff로 인해 NaN)
    rel_df = merged_df.iloc[1:].copy().reset_index(drop=True)

    print(f"[상대변환] 출력 shape: {rel_df.shape}")
    print(f"[상대변환] dx 통계: mean={rel_df['dx'].mean():.6f}, "
          f"std={rel_df['dx'].std():.6f}")
    print(f"[상대변환] dqw 통계: mean={rel_df['dqw'].mean():.6f}, "
          f"std={rel_df['dqw'].std():.6f} (1에 가까울수록 작은 회전)")

    return rel_df


# ============================================================
# 6. ZUPT (Zero Velocity Update) 필터링
# ============================================================

@dataclass
class ZUPTConfig:
    """ZUPT 감지 임계값 설정."""
    omega_threshold: float = 0.05   # rad/s -- 각속도 norm 임계값
    accel_threshold: float = 0.5    # m/s^2 -- (가속도 - 중력) norm 임계값
    gravity: float = 9.81           # m/s^2

    def __repr__(self) -> str:
        return (f"ZUPTConfig(omega_th={self.omega_threshold}, "
                f"accel_th={self.accel_threshold}, g={self.gravity})")


def detect_zupt(
    df: pd.DataFrame,
    config: ZUPTConfig = ZUPTConfig(),
) -> np.ndarray:
    """정지 상태(ZUPT) 구간을 감지한다.

    정지 조건: norm(omega) < omega_threshold AND norm(accel - gravity) < accel_threshold

    Args:
        df: wx, wy, wz, ax, ay, az 열을 포함하는 DataFrame
        config: ZUPT 임계값 설정

    Returns:
        is_stationary: bool 배열 (True = 정지)
    """
    omega = df[["wx", "wy", "wz"]].values
    accel = df[["ax", "ay", "az"]].values

    omega_norm = np.linalg.norm(omega, axis=1)
    # 중력 제거: az에서 g를 빼고 norm 계산
    accel_corrected = accel.copy()
    accel_corrected[:, 2] -= config.gravity
    accel_norm = np.linalg.norm(accel_corrected, axis=1)

    is_stationary = (omega_norm < config.omega_threshold) & \
                    (accel_norm < config.accel_threshold)

    n_stationary = is_stationary.sum()
    n_total = len(is_stationary)
    print(f"[ZUPT] 정지 샘플: {n_stationary}/{n_total} "
          f"({100 * n_stationary / n_total:.1f}%)")

    return is_stationary


def filter_zupt(
    df: pd.DataFrame,
    config: ZUPTConfig = ZUPTConfig(),
) -> Tuple[pd.DataFrame, np.ndarray]:
    """정지 구간을 감지하고 제거한다.

    Returns:
        (filtered_df, zupt_mask): 이동 구간만 남은 DataFrame과 원본 ZUPT 마스크
    """
    zupt_mask = detect_zupt(df, config)
    filtered_df = df[~zupt_mask].copy().reset_index(drop=True)
    print(f"[ZUPT] 필터링 후 샘플: {len(filtered_df)}")
    return filtered_df, zupt_mask


# ============================================================
# 7. 이상치 클리핑
# ============================================================

def clip_outliers(
    df: pd.DataFrame,
    omega_limit: float = 10.0,   # rad/s
    accel_limit: float = 50.0,   # m/s^2
) -> pd.DataFrame:
    """물리적 한계 기반으로 이상치를 클리핑한다."""
    df = df.copy()
    for col in ["wx", "wy", "wz"]:
        n_clipped = ((df[col] < -omega_limit) | (df[col] > omega_limit)).sum()
        df[col] = df[col].clip(-omega_limit, omega_limit)
        if n_clipped > 0:
            print(f"[클리핑] {col}: {n_clipped}개 클리핑됨")

    for col in ["ax", "ay", "az"]:
        n_clipped = ((df[col] < -accel_limit) | (df[col] > accel_limit)).sum()
        df[col] = df[col].clip(-accel_limit, accel_limit)
        if n_clipped > 0:
            print(f"[클리핑] {col}: {n_clipped}개 클리핑됨")

    # dt 이상치: 0 이하 또는 1초 초과
    if "dt" in df.columns:
        bad_dt = (df["dt"] <= 0) | (df["dt"] > 1.0)
        n_bad = bad_dt.sum()
        if n_bad > 0:
            print(f"[클리핑] dt 이상치 {n_bad}개 제거")
            df = df[~bad_dt].reset_index(drop=True)

    return df


# ============================================================
# 8. 시계열 기반 데이터 분할
# ============================================================

def split_temporal(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """시간 순서를 유지한 채 Train/Val/Test를 분할한다.

    셔플 없이 순차적으로 잘라내므로 시계열 데이터 누수가 없다.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "비율 합이 1이어야 합니다."

    n = len(df)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_df = df.iloc[:n_train].copy().reset_index(drop=True)
    val_df = df.iloc[n_train:n_train + n_val].copy().reset_index(drop=True)
    test_df = df.iloc[n_train + n_val:].copy().reset_index(drop=True)

    print(f"[분할] Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"[분할] 비율: {len(train_df)/n:.2f} / {len(val_df)/n:.2f} / "
          f"{len(test_df)/n:.2f}")
    return train_df, val_df, test_df


# ============================================================
# 9. 정규화 (StandardScaler -- train-only fit)
# ============================================================

@dataclass
class ScalerParams:
    """정규화 파라미터 (mean, std)를 저장한다."""
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (self.std + 1e-8)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * (self.std + 1e-8) + self.mean


def fit_scaler(train_data: np.ndarray) -> ScalerParams:
    """학습 데이터에서 mean/std를 계산한다.

    Args:
        train_data: shape (N, D)

    Returns:
        ScalerParams
    """
    mean = train_data.mean(axis=0)
    std = train_data.std(axis=0)
    print(f"[정규화] Mean: {mean}")
    print(f"[정규화] Std:  {std}")
    return ScalerParams(mean=mean, std=std)


# ============================================================
# 10. PyTorch Dataset
# ============================================================

INPUT_COLS = ["wx", "wy", "wz", "ax", "ay", "az", "dt"]
OUTPUT_COLS = ["dx", "dy", "dz", "dqx", "dqy", "dqz", "dqw"]


class IMUDataset(Dataset):
    """PINN 학습용 IMU Dataset.

    입력: (wx, wy, wz, ax, ay, az, dt) -- 7차원
    출력: (dx, dy, dz, dqx, dqy, dqz, dqw) -- 7차원
    """

    def __init__(
        self,
        df: pd.DataFrame,
        scaler_x: Optional[ScalerParams] = None,
        scaler_y: Optional[ScalerParams] = None,
    ):
        """
        Args:
            df: 전처리된 DataFrame
            scaler_x: 입력 정규화 파라미터 (None이면 정규화하지 않음)
            scaler_y: 출력 정규화 파라미터 (None이면 정규화하지 않음)
        """
        self.x = df[INPUT_COLS].values.astype(np.float32)
        self.y = df[OUTPUT_COLS].values.astype(np.float32)

        self.scaler_x = scaler_x
        self.scaler_y = scaler_y

        if scaler_x is not None:
            self.x = scaler_x.transform(self.x).astype(np.float32)
        if scaler_y is not None:
            self.y = scaler_y.transform(self.y).astype(np.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.x[idx]), torch.from_numpy(self.y[idx])


def create_dataloaders(
    train_ds: IMUDataset,
    val_ds: IMUDataset,
    test_ds: IMUDataset,
    batch_size: int = 512,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Train/Val/Test DataLoader를 생성한다.

    - Train: 셔플 ON (단일 스텝 매핑이므로 셔플 허용)
    - Val/Test: 셔플 OFF (시간순 평가 유지)
    """
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    print(f"[DataLoader] batch_size={batch_size}, "
          f"Train batches={len(train_loader)}, "
          f"Val batches={len(val_loader)}, "
          f"Test batches={len(test_loader)}")
    return train_loader, val_loader, test_loader


# ============================================================
# 11. 시각화 유틸리티
# ============================================================

def plot_split_overview(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Train/Val/Test 분할 구간을 시각화한다."""
    fig, axes = plt.subplots(3, 1, figsize=(15, 10))

    # 위치 변화량
    for i, (label, df, color) in enumerate([
        ("Train", train_df, "blue"),
        ("Val", val_df, "orange"),
        ("Test", test_df, "green"),
    ]):
        axes[0].plot(df["t"].values, df["dx"].values, color=color,
                     alpha=0.6, label=label, linewidth=0.5)
    axes[0].set_title("dx over Time (Split Regions)")
    axes[0].set_ylabel("dx (m)")
    axes[0].legend()

    # 각속도
    for label, df, color in [
        ("Train", train_df, "blue"),
        ("Val", val_df, "orange"),
        ("Test", test_df, "green"),
    ]:
        axes[1].plot(df["t"].values, df["wz"].values, color=color,
                     alpha=0.6, label=label, linewidth=0.5)
    axes[1].set_title("wz over Time (Split Regions)")
    axes[1].set_ylabel("wz (rad/s)")
    axes[1].legend()

    # 가속도
    for label, df, color in [
        ("Train", train_df, "blue"),
        ("Val", val_df, "orange"),
        ("Test", test_df, "green"),
    ]:
        axes[2].plot(df["t"].values, df["ax"].values, color=color,
                     alpha=0.6, label=label, linewidth=0.5)
    axes[2].set_title("ax over Time (Split Regions)")
    axes[2].set_xlabel("t (s)")
    axes[2].set_ylabel("ax (m/s^2)")
    axes[2].legend()

    plt.tight_layout()
    plt.show()


def plot_normalization_comparison(
    raw: np.ndarray,
    normalized: np.ndarray,
    col_names: list,
    title: str = "Before vs After Normalization",
) -> None:
    """정규화 전후 분포를 비교 시각화한다."""
    n_cols = len(col_names)
    fig, axes = plt.subplots(2, n_cols, figsize=(3 * n_cols, 6))

    for i, name in enumerate(col_names):
        axes[0, i].hist(raw[:, i], bins=50, alpha=0.7, edgecolor="k")
        axes[0, i].set_title(f"{name} (raw)")

        axes[1, i].hist(normalized[:, i], bins=50, alpha=0.7,
                        edgecolor="k", color="orange")
        axes[1, i].set_title(f"{name} (norm)")

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()


def plot_output_distributions(df: pd.DataFrame) -> None:
    """출력 변수(상대 변화량)의 분포를 시각화한다."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for i, col in enumerate(OUTPUT_COLS):
        r, c = divmod(i, 4)
        axes[r, c].hist(df[col].values, bins=100, edgecolor="k", alpha=0.7)
        axes[r, c].set_title(f"{col} Distribution")
        axes[r, c].axvline(0, color="red", linestyle="--", alpha=0.5)

    # 마지막 빈 서브플롯 제거
    axes[1, 3].axis("off")
    plt.suptitle("Output (Relative Change) Distributions", fontsize=14)
    plt.tight_layout()
    plt.show()


# ============================================================
# 12. 전체 파이프라인 실행
# ============================================================

def run_pipeline(
    imu_df: pd.DataFrame,
    odom_df: pd.DataFrame,
    zupt_config: ZUPTConfig = ZUPTConfig(),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    batch_size: int = 512,
    run_eda_flag: bool = True,
) -> Dict:
    """전체 데이터 전처리 파이프라인을 실행한다.

    Returns:
        dict: 파이프라인 결과물
            - train_loader, val_loader, test_loader
            - scaler_x, scaler_y
            - train_df, val_df, test_df
            - merged_df (전처리 전 통합 데이터)
    """
    print("=" * 60)
    print("PINN IMU 데이터 파이프라인 시작")
    print("=" * 60)

    # --- Step 1: EDA ---
    if run_eda_flag:
        print("\n>>> Step 1: EDA")
        run_eda(imu_df, odom_df)

    # --- Step 2: 타임스탬프 동기화 ---
    print("\n>>> Step 2: 타임스탬프 동기화")
    merged_df = synchronize_timestamps(imu_df, odom_df)

    # --- Step 3: 상대값 변환 ---
    print("\n>>> Step 3: 상대값 변환")
    rel_df = compute_relative_values(merged_df)

    # --- Step 4: 이상치 클리핑 ---
    print("\n>>> Step 4: 이상치 클리핑")
    rel_df = clip_outliers(rel_df)

    # --- Step 5: ZUPT 필터링 ---
    print("\n>>> Step 5: ZUPT 필터링")
    filtered_df, zupt_mask = filter_zupt(rel_df, zupt_config)

    # --- Step 6: 출력 분포 시각화 ---
    if run_eda_flag:
        print("\n>>> Step 6: 출력 분포 시각화")
        plot_output_distributions(filtered_df)

    # --- Step 7: 시계열 분할 ---
    print("\n>>> Step 7: 시계열 분할")
    train_df, val_df, test_df = split_temporal(
        filtered_df, train_ratio, val_ratio, test_ratio
    )

    # --- Step 8: 정규화 (train-only fit) ---
    print("\n>>> Step 8: 정규화 (train-only fit)")
    train_x = train_df[INPUT_COLS].values
    train_y = train_df[OUTPUT_COLS].values

    print("[입력 정규화]")
    scaler_x = fit_scaler(train_x)
    print("[출력 정규화]")
    scaler_y = fit_scaler(train_y)

    # --- Step 9: 정규화 전후 비교 ---
    if run_eda_flag:
        print("\n>>> Step 9: 정규화 비교 시각화")
        norm_x = scaler_x.transform(train_x)
        plot_normalization_comparison(train_x, norm_x, INPUT_COLS,
                                     "Input Normalization (Train)")
        norm_y = scaler_y.transform(train_y)
        plot_normalization_comparison(train_y, norm_y, OUTPUT_COLS,
                                     "Output Normalization (Train)")

    # --- Step 10: PyTorch Dataset & DataLoader ---
    print("\n>>> Step 10: PyTorch Dataset & DataLoader")
    train_ds = IMUDataset(train_df, scaler_x, scaler_y)
    val_ds = IMUDataset(val_df, scaler_x, scaler_y)
    test_ds = IMUDataset(test_df, scaler_x, scaler_y)

    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds, batch_size=batch_size, num_workers=2
    )

    # --- Step 11: 분할 시각화 ---
    if run_eda_flag:
        print("\n>>> Step 11: 분할 구간 시각화")
        plot_split_overview(train_df, val_df, test_df)

    # --- 완료 ---
    print("\n" + "=" * 60)
    print("파이프라인 완료!")
    print("=" * 60)

    # 샘플 배치 확인
    x_batch, y_batch = next(iter(train_loader))
    print(f"\n[검증] 배치 shape: X={x_batch.shape}, Y={y_batch.shape}")
    print(f"[검증] X dtype: {x_batch.dtype}, Y dtype: {y_batch.dtype}")
    print(f"[검증] X 범위: [{x_batch.min():.4f}, {x_batch.max():.4f}]")
    print(f"[검증] Y 범위: [{y_batch.min():.4f}, {y_batch.max():.4f}]")

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "scaler_x": scaler_x,
        "scaler_y": scaler_y,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "merged_df": merged_df,
        "zupt_mask": zupt_mask,
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
    }


# ============================================================
# 13. 메인 실행 블록 (Colab 셀에서 실행)
# ============================================================

if __name__ == "__main__":
    # --- CSV 로딩 ---
    imu_df, odom_df = load_csv_colab()

    # --- ZUPT 설정 (필요 시 조정) ---
    zupt_cfg = ZUPTConfig(
        omega_threshold=0.05,   # rad/s
        accel_threshold=0.5,    # m/s^2
        gravity=9.81,
    )

    # --- 파이프라인 실행 ---
    results = run_pipeline(
        imu_df, odom_df,
        zupt_config=zupt_cfg,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        batch_size=512,
        run_eda_flag=True,
    )

    # --- 결과 접근 ---
    train_loader = results["train_loader"]
    val_loader = results["val_loader"]
    test_loader = results["test_loader"]
    scaler_x = results["scaler_x"]
    scaler_y = results["scaler_y"]

    print("\n[사용법] 학습 루프에서:")
    print("  for x_batch, y_batch in train_loader:")
    print("      pred = model(x_batch)")
    print("      loss = criterion(pred, y_batch)")
    print("\n[사용법] 추론 후 역정규화:")
    print("  pred_real = scaler_y.inverse_transform(pred.numpy())")
