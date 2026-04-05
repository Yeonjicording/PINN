"""
PINN 기반 IMU 관성항법 모델 아키텍처 및 Physics-Informed Loss
==============================================================
Google Colab 환경에서 실행.
data_pipeline.py의 IMUDataset과 함께 사용.

구성:
  1. 쿼터니언 유틸리티 (PyTorch 텐서 연산)
  2. ResidualBlock: skip connection FC block
  3. PINNModel: Dual-head MLP (위치 + 자세)
  4. PhysicsLoss: 4가지 physics loss 통합
  5. PhysicsLossScheduler: curriculum learning
  6. BaselineModel: 선형 회귀 베이스라인
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


# ============================================================
# 1. 쿼터니언 유틸리티 (PyTorch)
# ============================================================

def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    """쿼터니언을 단위 쿼터니언으로 정규화한다.

    Args:
        q: shape (..., 4) -- [qx, qy, qz, qw]

    Returns:
        정규화된 쿼터니언, shape (..., 4)
    """
    norm = torch.norm(q, dim=-1, keepdim=True).clamp(min=1e-8)
    return q / norm


def quat_to_rotation_matrix(q: torch.Tensor) -> torch.Tensor:
    """쿼터니언을 3x3 회전 행렬로 변환한다 (Hamilton convention).

    Args:
        q: shape (B, 4) -- [qx, qy, qz, qw]

    Returns:
        R: shape (B, 3, 3) -- 회전 행렬
    """
    q = quat_normalize(q)
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    # 회전 행렬 요소 계산
    r00 = 1 - 2 * (qy * qy + qz * qz)
    r01 = 2 * (qx * qy - qz * qw)
    r02 = 2 * (qx * qz + qy * qw)

    r10 = 2 * (qx * qy + qz * qw)
    r11 = 1 - 2 * (qx * qx + qz * qz)
    r12 = 2 * (qy * qz - qx * qw)

    r20 = 2 * (qx * qz - qy * qw)
    r21 = 2 * (qy * qz + qx * qw)
    r22 = 1 - 2 * (qx * qx + qy * qy)

    # (B, 3, 3)으로 조립
    R = torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=-2)

    return R


def quat_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """두 쿼터니언의 곱 (Hamilton convention).

    Args:
        q1, q2: shape (..., 4) -- [qx, qy, qz, qw]

    Returns:
        q_out: shape (..., 4)
    """
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]

    qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2

    return torch.stack([qx, qy, qz, qw], dim=-1)


# ============================================================
# 2. Residual Block
# ============================================================

class ResidualBlock(nn.Module):
    """Residual connection이 있는 2-layer FC block.

    구조: x -> Linear -> LayerNorm -> SiLU -> Dropout
            -> Linear -> LayerNorm -> + skip -> SiLU -> Dropout
    """

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.act(self.net(x) + x))


# ============================================================
# 3. PINN Model (Dual-Head MLP)
# ============================================================

class PINNModel(nn.Module):
    """Physics-Informed Neural Network for IMU Dead Reckoning.

    Dual-head 구조:
      - Shared backbone: FC layers + Residual blocks
      - Position head: 변위 예측 (dx, dy, dz)
      - Quaternion head: 상대 회전 예측 (dqx, dqy, dqz, dqw) + L2 normalize

    Args:
        input_dim: 입력 차원 (기본 7: wx, wy, wz, ax, ay, az, dt)
        hidden_dim: 히든 레이어 차원 (기본 256)
        n_residual_blocks: Residual block 수 (기본 2)
        dropout: 드롭아웃 비율 (기본 0.1)
        normalize_quat: 쿼터니언 출력에 L2 정규화 적용 여부 (기본 True)
    """

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 256,
        n_residual_blocks: int = 2,
        dropout: float = 0.1,
        normalize_quat: bool = True,
    ):
        super().__init__()
        self.normalize_quat = normalize_quat

        # --- Shared Backbone ---
        # 입력 투사 (2 FC layers)
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # Residual blocks
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout) for _ in range(n_residual_blocks)]
        )

        # --- Position Head (dx, dy, dz) ---
        head_dim = hidden_dim // 2
        self.pos_head = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 3),
        )

        # --- Quaternion Head (dqx, dqy, dqz, dqw) ---
        self.quat_head = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 4),
        )

        # 가중치 초기화
        self._init_weights()

    def _init_weights(self):
        """Xavier uniform 초기화. 쿼터니언 헤드의 bias를 identity 근처로 설정."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # 쿼터니언 헤드 마지막 레이어 bias를 (0,0,0,1) 근처로 초기화
        # -> identity rotation (변화 없음)에 해당
        # 정규화된 공간에서의 bias이므로 정확한 값은 학습 중 조정됨
        quat_last = self.quat_head[-1]
        if hasattr(quat_last, 'bias') and quat_last.bias is not None:
            with torch.no_grad():
                quat_last.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 1.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: shape (B, 7) -- [wx, wy, wz, ax, ay, az, dt] (정규화됨)

        Returns:
            out: shape (B, 7) -- [dx, dy, dz, dqx, dqy, dqz, dqw] (정규화됨)
        """
        # Shared backbone
        h = self.input_proj(x)
        h = self.residual_blocks(h)

        # Dual heads
        pos = self.pos_head(h)        # (B, 3)
        quat = self.quat_head(h)      # (B, 4)

        # 쿼터니언 정규화 (단위 쿼터니언 제약)
        if self.normalize_quat:
            quat = quat_normalize(quat)

        # 결합
        out = torch.cat([pos, quat], dim=-1)  # (B, 7)
        return out

    def predict_split(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """위치와 자세를 분리하여 반환한다 (디버깅/분석용).

        Returns:
            (pos, quat): pos shape (B, 3), quat shape (B, 4)
        """
        h = self.input_proj(x)
        h = self.residual_blocks(h)
        pos = self.pos_head(h)
        quat = self.quat_head(h)
        if self.normalize_quat:
            quat = quat_normalize(quat)
        return pos, quat

    def count_parameters(self) -> int:
        """학습 가능한 파라미터 수를 반환한다."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# 4. Physics-Informed Loss Function
# ============================================================

@dataclass
class PhysicsLossConfig:
    """Physics Loss 하이퍼파라미터 설정.

    Attributes:
        w_pos: 위치 데이터 loss 가중치
        w_quat: 자세 데이터 loss 가중치 (gyro trust priority)
        lambda_nh: Non-holonomic constraint 가중치
        lambda_mag: Magnitude regularization 가중치
        lambda_quat: Quaternion unit norm 가중치
        max_speed: 로봇 최대 속도 (m/s)
        max_omega: 로봇 최대 각속도 (rad/s)
        dt_nominal: 명목 타임스텝 (s) -- magnitude 계산 기준
    """
    w_pos: float = 1.0
    w_quat: float = 5.0
    lambda_nh: float = 0.1
    lambda_mag: float = 0.01
    lambda_quat: float = 0.1
    max_speed: float = 1.5       # m/s (Agile Scout)
    max_omega: float = 1.0       # rad/s
    dt_nominal: float = 0.02     # 50 Hz IMU 기준


class PhysicsLoss(nn.Module):
    """PINN Physics-Informed Loss Function.

    총 Loss = L_data + lambda_nh * L_nh + lambda_mag * L_mag + lambda_quat * L_quat

    이 클래스는 역정규화 후 실제 물리 단위에서 physics loss를 계산한다.
    Data loss는 정규화된 공간에서 계산하여 학습 안정성을 유지한다.

    Args:
        scaler_y: 출력 정규화 파라미터 (data_pipeline.ScalerParams)
                  .mean, .std 속성이 있는 객체. numpy array.
        config: PhysicsLossConfig
    """

    def __init__(self, scaler_y, config: PhysicsLossConfig = PhysicsLossConfig()):
        super().__init__()
        self.config = config

        # scaler 파라미터를 buffer로 등록 (GPU 이동 시 함께 이동)
        if scaler_y is not None:
            import numpy as np
            y_mean = np.array(scaler_y.mean, dtype=np.float32)
            y_std = np.array(scaler_y.std, dtype=np.float32) + 1e-8
            self.register_buffer(
                "y_mean", torch.from_numpy(y_mean)
            )
            self.register_buffer(
                "y_std", torch.from_numpy(y_std)
            )
        else:
            # scaler 없이 사용 시 (이미 실제 단위인 경우)
            self.register_buffer("y_mean", torch.zeros(7))
            self.register_buffer("y_std", torch.ones(7))

        # Magnitude 제한값 계산 (실제 단위)
        max_dx = config.max_speed * config.dt_nominal  # 단일 스텝 최대 변위
        max_dq = math.sin(config.max_omega * config.dt_nominal / 2)  # 최대 쿼터니언 변화
        # 약간의 여유 (1.5배) -- hard constraint가 아닌 soft penalty
        self.register_buffer("max_pos", torch.tensor([max_dx, max_dx, max_dx]) * 1.5)
        self.register_buffer("max_quat", torch.tensor([max_dq, max_dq, max_dq]) * 1.5)

    def _inverse_transform(self, y_norm: torch.Tensor) -> torch.Tensor:
        """정규화된 출력을 실제 단위로 역변환한다.

        Args:
            y_norm: shape (B, 7) -- 정규화된 예측/GT

        Returns:
            y_real: shape (B, 7) -- 실제 단위
        """
        return y_norm * self.y_std + self.y_mean

    def data_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """데이터 손실 (정규화된 공간에서 MSE).

        Gyroscope trust priority: 자세 loss에 더 높은 가중치.

        Args:
            pred: shape (B, 7) -- 정규화된 예측
            target: shape (B, 7) -- 정규화된 GT

        Returns:
            (total_data_loss, detail_dict)
        """
        pos_loss = F.mse_loss(pred[:, :3], target[:, :3])
        quat_loss = F.mse_loss(pred[:, 3:], target[:, 3:])

        total = self.config.w_pos * pos_loss + self.config.w_quat * quat_loss

        return total, {
            "pos_mse": pos_loss.detach(),
            "quat_mse": quat_loss.detach(),
        }

    def non_holonomic_loss(
        self,
        pred_real: torch.Tensor,
        input_x: torch.Tensor,
    ) -> torch.Tensor:
        """Non-Holonomic Constraint Loss.

        Body frame에서 lateral (y) 및 vertical (z) 속도가 0에 가까워야 한다.
        현재 자세를 근사하기 위해 예측된 dq를 사용하여 회전 행렬을 구성한다.

        실제 운용에서는 누적 자세(현재 orientation)가 필요하지만,
        단일 스텝 예측에서는 상대 쿼터니언이 작으므로
        identity에 가까운 회전으로 근사한다.
        여기서는 예측된 dq 자체를 회전으로 사용하여
        world frame 변위를 body frame으로 변환한다.

        Args:
            pred_real: shape (B, 7) -- 실제 단위 예측 [dx, dy, dz, dqx, dqy, dqz, dqw]
            input_x: shape (B, 7) -- 정규화된 입력 (현재 미사용, 확장용)

        Returns:
            L_nh: scalar
        """
        dx = pred_real[:, :3]     # (B, 3)
        dq = pred_real[:, 3:7]    # (B, 4) -- [dqx, dqy, dqz, dqw]

        # 쿼터니언 -> 회전 행렬
        R = quat_to_rotation_matrix(dq)  # (B, 3, 3)

        # World frame 변위를 body frame으로 변환: v_body = R^T * dx
        # R은 body->world 변환이므로, R^T가 world->body
        dx_unsq = dx.unsqueeze(-1)        # (B, 3, 1)
        v_body = torch.bmm(R.transpose(1, 2), dx_unsq).squeeze(-1)  # (B, 3)

        # Lateral (y) 및 vertical (z) 속도 페널티
        v_y = v_body[:, 1]
        v_z = v_body[:, 2]

        L_nh = torch.mean(v_y ** 2 + v_z ** 2)
        return L_nh

    def magnitude_loss(self, pred_real: torch.Tensor) -> torch.Tensor:
        """Magnitude Regularization Loss.

        물리적 최대값을 초과하는 예측에 quadratic penalty.

        Args:
            pred_real: shape (B, 7) -- 실제 단위 예측

        Returns:
            L_mag: scalar
        """
        dx_abs = pred_real[:, :3].abs()   # (B, 3)
        dq_abs = pred_real[:, 3:6].abs()  # (B, 3) -- qx, qy, qz만 (qw 제외)

        # ReLU(|val| - max)^2
        pos_penalty = F.relu(dx_abs - self.max_pos) ** 2
        quat_penalty = F.relu(dq_abs - self.max_quat) ** 2

        L_mag = torch.mean(pos_penalty) + torch.mean(quat_penalty)
        return L_mag

    def quaternion_norm_loss(self, pred: torch.Tensor) -> torch.Tensor:
        """Quaternion Unit Norm Constraint Loss.

        ||dq||^2 = 1 제약. 네트워크에서 이미 normalize하지만,
        정규화된 공간의 출력을 역변환한 후의 값에 적용한다.

        실제로는 모델 출력단에서 normalize를 수행하므로
        이 loss는 역정규화 과정에서의 norm 왜곡을 보정하는 역할이다.

        Args:
            pred: shape (B, 7) -- 정규화된 예측

        Returns:
            L_quat: scalar
        """
        # 역정규화 후 쿼터니언 norm 계산
        pred_real = self._inverse_transform(pred)
        dq = pred_real[:, 3:7]  # (B, 4)
        norm_sq = torch.sum(dq ** 2, dim=-1)  # (B,)
        L_quat = torch.mean((norm_sq - 1.0) ** 2)
        return L_quat

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        input_x: torch.Tensor,
        lambdas: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """총 Physics-Informed Loss를 계산한다.

        Args:
            pred: shape (B, 7) -- 정규화된 예측
            target: shape (B, 7) -- 정규화된 GT
            input_x: shape (B, 7) -- 정규화된 입력
            lambdas: 가중치 오버라이드 dict (스케줄링용)
                     keys: 'lambda_nh', 'lambda_mag', 'lambda_quat'

        Returns:
            (total_loss, loss_dict): 총 loss와 개별 loss 상세
        """
        cfg = self.config
        lam_nh = lambdas.get("lambda_nh", cfg.lambda_nh) if lambdas else cfg.lambda_nh
        lam_mag = lambdas.get("lambda_mag", cfg.lambda_mag) if lambdas else cfg.lambda_mag
        lam_quat = lambdas.get("lambda_quat", cfg.lambda_quat) if lambdas else cfg.lambda_quat

        # (1) Data Loss (정규화 공간)
        L_data, data_detail = self.data_loss(pred, target)

        # (2) 역정규화 -> 실제 단위
        pred_real = self._inverse_transform(pred)

        # (3) Non-Holonomic Loss (실제 단위)
        L_nh = self.non_holonomic_loss(pred_real, input_x)

        # (4) Magnitude Loss (실제 단위)
        L_mag = self.magnitude_loss(pred_real)

        # (5) Quaternion Norm Loss
        L_quat = self.quaternion_norm_loss(pred)

        # 총 Loss
        L_total = L_data + lam_nh * L_nh + lam_mag * L_mag + lam_quat * L_quat

        loss_dict = {
            "total": L_total.detach(),
            "data": L_data.detach(),
            "pos_mse": data_detail["pos_mse"],
            "quat_mse": data_detail["quat_mse"],
            "nh": L_nh.detach(),
            "mag": L_mag.detach(),
            "quat_norm": L_quat.detach(),
            # 가중치 적용 후 값
            "nh_weighted": (lam_nh * L_nh).detach(),
            "mag_weighted": (lam_mag * L_mag).detach(),
            "quat_weighted": (lam_quat * L_quat).detach(),
        }

        return L_total, loss_dict


# ============================================================
# 5. Physics Loss 가중치 스케줄러 (Curriculum Learning)
# ============================================================

class PhysicsLossScheduler:
    """Physics loss 가중치를 학습 진행에 따라 점진적으로 증가시킨다.

    Curriculum learning: 초기에는 데이터 loss에 집중, 이후 physics 제약 강화.

    lambda(epoch) = lambda_final * min(1.0, epoch / warmup_epochs)

    Args:
        config: PhysicsLossConfig (최종 가중치 값)
        warmup_epochs: physics loss를 최종 값까지 올리는 데 걸리는 에폭 수
    """

    def __init__(self, config: PhysicsLossConfig, warmup_epochs: int = 20):
        self.config = config
        self.warmup_epochs = warmup_epochs

    def get_lambdas(self, epoch: int) -> Dict[str, float]:
        """현재 에폭에 해당하는 physics loss 가중치를 반환한다.

        Args:
            epoch: 현재 에폭 번호 (0-indexed)

        Returns:
            dict: {'lambda_nh': ..., 'lambda_mag': ..., 'lambda_quat': ...}
        """
        scale = min(1.0, epoch / max(1, self.warmup_epochs))
        return {
            "lambda_nh": self.config.lambda_nh * scale,
            "lambda_mag": self.config.lambda_mag * scale,
            "lambda_quat": self.config.lambda_quat * scale,
        }

    def __repr__(self) -> str:
        return (f"PhysicsLossScheduler(warmup={self.warmup_epochs}, "
                f"nh={self.config.lambda_nh}, mag={self.config.lambda_mag}, "
                f"quat={self.config.lambda_quat})")


# ============================================================
# 6. Baseline Model (선형 회귀)
# ============================================================

class BaselineModel(nn.Module):
    """선형 베이스라인 모델.

    단순 선형 변환으로 IMU -> 변화량 매핑.
    PINN 모델의 비선형 모델링 기여도를 정량화하는 기준점.
    """

    def __init__(self, input_dim: int = 7, output_dim: int = 7):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# 7. 모델 생성 헬퍼
# ============================================================

def create_model(
    model_type: str = "pinn",
    hidden_dim: int = 256,
    n_residual_blocks: int = 2,
    dropout: float = 0.1,
    device: str = "cuda",
) -> nn.Module:
    """모델을 생성하고 디바이스에 올린다.

    Args:
        model_type: "pinn", "pinn_light", "baseline"
        hidden_dim: 히든 차원 (pinn 전용)
        n_residual_blocks: residual block 수 (pinn 전용)
        dropout: 드롭아웃 비율
        device: "cuda" 또는 "cpu"

    Returns:
        model: nn.Module
    """
    if not torch.cuda.is_available() and device == "cuda":
        print("[WARNING] CUDA 불가. CPU로 폴백.")
        device = "cpu"

    if model_type == "pinn":
        model = PINNModel(
            input_dim=7,
            hidden_dim=hidden_dim,
            n_residual_blocks=n_residual_blocks,
            dropout=dropout,
        )
    elif model_type == "pinn_light":
        model = PINNModel(
            input_dim=7,
            hidden_dim=128,
            n_residual_blocks=1,
            dropout=dropout,
        )
    elif model_type == "baseline":
        model = BaselineModel(input_dim=7, output_dim=7)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[모델] {model_type} | 파라미터: {n_params:,} | 디바이스: {device}")
    return model


def create_physics_loss(
    scaler_y,
    config: Optional[PhysicsLossConfig] = None,
    device: str = "cuda",
) -> PhysicsLoss:
    """PhysicsLoss를 생성하고 디바이스에 올린다.

    Args:
        scaler_y: data_pipeline.ScalerParams (mean, std 속성)
        config: PhysicsLossConfig (None이면 기본값)
        device: "cuda" 또는 "cpu"

    Returns:
        PhysicsLoss 인스턴스
    """
    if not torch.cuda.is_available() and device == "cuda":
        device = "cpu"

    if config is None:
        config = PhysicsLossConfig()

    criterion = PhysicsLoss(scaler_y, config).to(device)
    print(f"[Loss] PhysicsLoss | w_pos={config.w_pos}, w_quat={config.w_quat}")
    print(f"       lambda_nh={config.lambda_nh}, lambda_mag={config.lambda_mag}, "
          f"lambda_quat={config.lambda_quat}")
    return criterion


# ============================================================
# 8. 사용 예시 (Colab 셀에서 실행)
# ============================================================

if __name__ == "__main__":
    # --- 모델 생성 ---
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("모델 아키텍처 검증")
    print("=" * 60)

    # PINN 모델
    model = create_model("pinn", hidden_dim=256, n_residual_blocks=2, device=device)
    print(f"\nPINN 모델 구조:")
    print(model)
    print(f"\n학습 가능 파라미터: {model.count_parameters():,}")

    # 베이스라인
    baseline = create_model("baseline", device=device)
    print(f"\n베이스라인 파라미터: {baseline.count_parameters():,}")

    # --- Forward pass 검증 ---
    print("\n" + "=" * 60)
    print("Forward Pass 검증")
    print("=" * 60)

    x_dummy = torch.randn(32, 7, device=device)  # 배치 32, 입력 7
    with torch.no_grad():
        y_pred = model(x_dummy)
        y_base = baseline(x_dummy)

    print(f"입력: {x_dummy.shape}")
    print(f"PINN 출력: {y_pred.shape}")
    print(f"베이스라인 출력: {y_base.shape}")

    # 쿼터니언 norm 확인
    quat_norms = torch.norm(y_pred[:, 3:7], dim=-1)
    print(f"\n쿼터니언 norm (PINN): mean={quat_norms.mean():.6f}, "
          f"std={quat_norms.std():.6f} (1.0이어야 함)")

    # --- Physics Loss 검증 (scaler 없이) ---
    print("\n" + "=" * 60)
    print("Physics Loss 검증 (더미 scaler)")
    print("=" * 60)

    # 더미 scaler (정규화 없는 척)
    class DummyScaler:
        mean = [0.0] * 7
        std = [1.0] * 7

    criterion = create_physics_loss(DummyScaler(), device=device)

    y_target = torch.randn(32, 7, device=device)
    loss, loss_dict = criterion(y_pred, y_target, x_dummy)

    print(f"\nTotal Loss: {loss.item():.6f}")
    for k, v in loss_dict.items():
        print(f"  {k}: {v.item():.6f}")

    # --- Scheduler 검증 ---
    print("\n" + "=" * 60)
    print("Physics Loss Scheduler 검증")
    print("=" * 60)

    scheduler = PhysicsLossScheduler(PhysicsLossConfig(), warmup_epochs=20)
    for epoch in [0, 5, 10, 15, 20, 50]:
        lambdas = scheduler.get_lambdas(epoch)
        print(f"  Epoch {epoch:3d}: nh={lambdas['lambda_nh']:.4f}, "
              f"mag={lambdas['lambda_mag']:.5f}, quat={lambdas['lambda_quat']:.4f}")

    print("\n[완료] 모델 및 Loss 검증 성공.")
