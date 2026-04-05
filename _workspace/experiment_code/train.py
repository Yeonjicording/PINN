"""
PINN 기반 IMU 관성항법 모델 -- 학습 스크립트
=============================================
Google Colab 환경에서 실행.
data_pipeline.py, model.py와 함께 사용.

사용법 (Colab):
    !python train.py
    또는 셀에서:
        from train import Trainer, TrainingConfig
        trainer = Trainer(config)
        trainer.fit(train_loader, val_loader, scaler_y)
"""

import os
import sys
import time
import copy
import random
import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 0. 재현성 설정
# ============================================================

def set_seed(seed: int = 42) -> None:
    """모든 난수 시드를 고정하여 재현성을 보장한다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[재현성] 시드 고정: {seed}")
    print(f"[재현성] cudnn.deterministic={torch.backends.cudnn.deterministic}")
    print(f"[재현성] cudnn.benchmark={torch.backends.cudnn.benchmark}")


# ============================================================
# 1. 학습 설정 (TrainingConfig)
# ============================================================

@dataclass
class TrainingConfig:
    """학습 하이퍼파라미터 및 설정을 관리한다.

    모든 하이퍼파라미터를 한 곳에서 관리하여
    실험 재현 및 비교를 용이하게 한다.
    """
    # --- 모델 ---
    model_type: str = "pinn"
    hidden_dim: int = 256
    num_blocks: int = 2
    dropout: float = 0.1

    # --- 최적화 ---
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"          # "adam" | "adamw" | "sgd"

    # --- 학습 루프 ---
    epochs: int = 300
    batch_size: int = 256
    grad_clip: float = 1.0

    # --- 스케줄러 ---
    scheduler: str = "cosine"         # "cosine" | "plateau"
    # CosineAnnealing
    cosine_T_max: int = 0             # 0이면 epochs로 자동 설정
    cosine_eta_min: float = 1e-6
    # ReduceLROnPlateau
    plateau_factor: float = 0.5
    plateau_patience: int = 10
    plateau_min_lr: float = 1e-6

    # --- 조기 종료 ---
    patience: int = 30
    min_delta: float = 1e-6

    # --- Physics Loss ---
    w_pos: float = 1.0
    w_quat: float = 5.0
    lambda_nh: float = 0.1
    lambda_mag: float = 0.01
    lambda_quat: float = 1.0
    warmup_epochs: int = 50

    # --- Physics Loss 제약 파라미터 ---
    max_speed: float = 1.5
    max_omega: float = 1.0
    dt_nominal: float = 0.02

    # --- 재현성 ---
    seed: int = 42

    # --- Mixed Precision ---
    use_amp: bool = True

    # --- 저장 ---
    save_dir: str = "./checkpoints"
    experiment_name: str = "pinn_imu"

    # --- 로깅 ---
    log_interval: int = 10            # 매 N 배치마다 로그 출력
    plot_every: int = 10              # 매 N 에폭마다 학습 곡선 갱신

    def to_dict(self) -> Dict:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"[설정] 저장됨: {path}")

    @classmethod
    def load(cls, path: str) -> "TrainingConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(**d)


# ============================================================
# 2. 학습 이력 추적기 (History)
# ============================================================

@dataclass
class TrainingHistory:
    """에폭별 학습 메트릭을 기록한다."""
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    train_data_loss: List[float] = field(default_factory=list)
    val_data_loss: List[float] = field(default_factory=list)
    train_nh_loss: List[float] = field(default_factory=list)
    val_nh_loss: List[float] = field(default_factory=list)
    train_mag_loss: List[float] = field(default_factory=list)
    val_mag_loss: List[float] = field(default_factory=list)
    train_quat_loss: List[float] = field(default_factory=list)
    val_quat_loss: List[float] = field(default_factory=list)
    train_pos_mse: List[float] = field(default_factory=list)
    val_pos_mse: List[float] = field(default_factory=list)
    train_quat_mse: List[float] = field(default_factory=list)
    val_quat_mse: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)
    epoch_times: List[float] = field(default_factory=list)
    lambda_nh_history: List[float] = field(default_factory=list)
    lambda_mag_history: List[float] = field(default_factory=list)
    lambda_quat_history: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


# ============================================================
# 3. 조기 종료 (EarlyStopping)
# ============================================================

class EarlyStopping:
    """Validation loss 기반 조기 종료.

    patience 에폭 동안 val_loss가 개선되지 않으면 학습을 중단한다.
    """

    def __init__(self, patience: int = 30, min_delta: float = 1e-6):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False
        self.best_epoch = 0

    def step(self, val_loss: float, epoch: int) -> bool:
        """검증 손실을 확인하고 종료 여부를 판단한다.

        Args:
            val_loss: 현재 에폭의 검증 손실
            epoch: 현재 에폭 번호

        Returns:
            True면 학습 계속, False면 종료
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch
            return True  # 개선됨
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"\n[조기 종료] {self.patience} 에폭 동안 개선 없음. "
                      f"최적 에폭: {self.best_epoch} (val_loss={self.best_loss:.6f})")
            return False  # 개선 안됨

    def __repr__(self) -> str:
        return (f"EarlyStopping(patience={self.patience}, "
                f"best={self.best_loss:.6f}, counter={self.counter})")


# ============================================================
# 4. Trainer 클래스
# ============================================================

class Trainer:
    """PINN IMU 모델 학습을 관리하는 클래스.

    - 학습/검증 루프
    - PhysicsLossScheduler (curriculum learning)
    - 체크포인트 저장/로드
    - 학습 곡선 시각화
    - Mixed Precision Training (AMP)
    """

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.history = TrainingHistory()
        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.scheduler_obj = None
        self.criterion = None
        self.physics_scheduler = None
        self.early_stopping = EarlyStopping(
            patience=config.patience, min_delta=config.min_delta
        )
        self.best_model_state = None
        self.scaler_amp = None  # GradScaler for AMP

        # 저장 디렉토리
        self.save_dir = Path(config.save_dir) / config.experiment_name
        self.save_dir.mkdir(parents=True, exist_ok=True)

        print(f"[Trainer] 디바이스: {self.device}")
        if self.device.type == "cuda":
            print(f"[Trainer] GPU: {torch.cuda.get_device_name(0)}")
            print(f"[Trainer] VRAM: "
                  f"{torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    def _build_model(self) -> nn.Module:
        """모델을 생성한다."""
        from model import create_model
        model = create_model(
            model_type=self.config.model_type,
            hidden_dim=self.config.hidden_dim,
            n_residual_blocks=self.config.num_blocks,
            dropout=self.config.dropout,
            device=str(self.device),
        )
        return model

    def _build_criterion(self, scaler_y) -> nn.Module:
        """Physics-Informed Loss를 생성한다."""
        from model import PhysicsLossConfig, create_physics_loss
        loss_config = PhysicsLossConfig(
            w_pos=self.config.w_pos,
            w_quat=self.config.w_quat,
            lambda_nh=self.config.lambda_nh,
            lambda_mag=self.config.lambda_mag,
            lambda_quat=self.config.lambda_quat,
            max_speed=self.config.max_speed,
            max_omega=self.config.max_omega,
            dt_nominal=self.config.dt_nominal,
        )
        criterion = create_physics_loss(
            scaler_y=scaler_y,
            config=loss_config,
            device=str(self.device),
        )
        return criterion

    def _build_physics_scheduler(self):
        """Physics Loss 가중치 스케줄러를 생성한다."""
        from model import PhysicsLossConfig, PhysicsLossScheduler
        loss_config = PhysicsLossConfig(
            lambda_nh=self.config.lambda_nh,
            lambda_mag=self.config.lambda_mag,
            lambda_quat=self.config.lambda_quat,
        )
        return PhysicsLossScheduler(
            config=loss_config,
            warmup_epochs=self.config.warmup_epochs,
        )

    def _build_optimizer(self) -> optim.Optimizer:
        """옵티마이저를 생성한다."""
        name = self.config.optimizer.lower()
        if name == "adam":
            return optim.Adam(
                self.model.parameters(),
                lr=self.config.lr,
                weight_decay=self.config.weight_decay,
            )
        elif name == "adamw":
            return optim.AdamW(
                self.model.parameters(),
                lr=self.config.lr,
                weight_decay=self.config.weight_decay,
            )
        elif name == "sgd":
            return optim.SGD(
                self.model.parameters(),
                lr=self.config.lr,
                momentum=0.9,
                weight_decay=self.config.weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {name}")

    def _build_scheduler(self):
        """학습률 스케줄러를 생성한다."""
        name = self.config.scheduler.lower()
        if name == "cosine":
            T_max = self.config.cosine_T_max or self.config.epochs
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=T_max,
                eta_min=self.config.cosine_eta_min,
            )
        elif name == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=self.config.plateau_factor,
                patience=self.config.plateau_patience,
                min_lr=self.config.plateau_min_lr,
                verbose=True,
            )
        else:
            raise ValueError(f"Unknown scheduler: {name}")

    # --------------------------------------------------------
    # 학습 / 검증 루프
    # --------------------------------------------------------

    def _train_one_epoch(
        self,
        train_loader: DataLoader,
        lambdas: Dict[str, float],
        epoch: int,
    ) -> Dict[str, float]:
        """1 에폭 학습을 수행한다.

        Returns:
            에폭 평균 loss 딕셔너리
        """
        self.model.train()
        running = {
            "total": 0.0, "data": 0.0, "nh": 0.0, "mag": 0.0,
            "quat_norm": 0.0, "pos_mse": 0.0, "quat_mse": 0.0,
        }
        n_batches = 0

        use_amp = self.config.use_amp and self.device.type == "cuda"

        for batch_idx, (x_batch, y_batch) in enumerate(train_loader):
            x_batch = x_batch.to(self.device, non_blocking=True)
            y_batch = y_batch.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    pred = self.model(x_batch)
                    loss, loss_dict = self.criterion(
                        pred, y_batch, x_batch, lambdas=lambdas
                    )
                self.scaler_amp.scale(loss).backward()
                if self.config.grad_clip > 0:
                    self.scaler_amp.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.grad_clip
                    )
                self.scaler_amp.step(self.optimizer)
                self.scaler_amp.update()
            else:
                pred = self.model(x_batch)
                loss, loss_dict = self.criterion(
                    pred, y_batch, x_batch, lambdas=lambdas
                )
                loss.backward()
                if self.config.grad_clip > 0:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.grad_clip
                    )
                self.optimizer.step()

            # 누적
            for key in running:
                running[key] += loss_dict[key].item()
            n_batches += 1

            # 배치 로그
            if (batch_idx + 1) % self.config.log_interval == 0:
                avg_loss = running["total"] / n_batches
                print(f"  [Train] Epoch {epoch} | "
                      f"Batch {batch_idx + 1}/{len(train_loader)} | "
                      f"Loss: {avg_loss:.6f}", end="\r")

        # 에폭 평균
        for key in running:
            running[key] /= max(n_batches, 1)

        return running

    @torch.no_grad()
    def _validate(
        self,
        val_loader: DataLoader,
        lambdas: Dict[str, float],
    ) -> Dict[str, float]:
        """검증 데이터에 대한 loss를 계산한다.

        Returns:
            에폭 평균 loss 딕셔너리
        """
        self.model.eval()
        running = {
            "total": 0.0, "data": 0.0, "nh": 0.0, "mag": 0.0,
            "quat_norm": 0.0, "pos_mse": 0.0, "quat_mse": 0.0,
        }
        n_batches = 0

        use_amp = self.config.use_amp and self.device.type == "cuda"

        for x_batch, y_batch in val_loader:
            x_batch = x_batch.to(self.device, non_blocking=True)
            y_batch = y_batch.to(self.device, non_blocking=True)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    pred = self.model(x_batch)
                    _, loss_dict = self.criterion(
                        pred, y_batch, x_batch, lambdas=lambdas
                    )
            else:
                pred = self.model(x_batch)
                _, loss_dict = self.criterion(
                    pred, y_batch, x_batch, lambdas=lambdas
                )

            for key in running:
                running[key] += loss_dict[key].item()
            n_batches += 1

        for key in running:
            running[key] /= max(n_batches, 1)

        return running

    # --------------------------------------------------------
    # 메인 학습 루프
    # --------------------------------------------------------

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        scaler_y,
        resume_path: Optional[str] = None,
    ) -> TrainingHistory:
        """전체 학습을 수행한다.

        Args:
            train_loader: 학습 DataLoader
            val_loader: 검증 DataLoader
            scaler_y: 출력 정규화 파라미터 (ScalerParams)
            resume_path: 학습 재개용 체크포인트 경로 (Optional)

        Returns:
            TrainingHistory
        """
        # --- 구성 요소 초기화 ---
        self.model = self._build_model()
        self.criterion = self._build_criterion(scaler_y)
        self.physics_scheduler = self._build_physics_scheduler()
        self.optimizer = self._build_optimizer()
        self.scheduler_obj = self._build_scheduler()

        if self.config.use_amp and self.device.type == "cuda":
            self.scaler_amp = torch.amp.GradScaler("cuda")
            print("[AMP] Mixed Precision Training 활성화")
        else:
            self.scaler_amp = None
            if self.config.use_amp and self.device.type != "cuda":
                print("[AMP] CPU 환경 -- Mixed Precision 비활성화")

        start_epoch = 0

        # --- 학습 재개 ---
        if resume_path and os.path.exists(resume_path):
            start_epoch = self.load_checkpoint(resume_path)
            print(f"[재개] 에폭 {start_epoch}부터 학습 재개")

        # --- 설정 저장 ---
        self.config.save(str(self.save_dir / "config.json"))

        # --- 학습 루프 ---
        print("\n" + "=" * 70)
        print(f"학습 시작 | 모델: {self.config.model_type} | "
              f"에폭: {self.config.epochs} | "
              f"디바이스: {self.device}")
        print(f"  Optimizer: {self.config.optimizer} | "
              f"LR: {self.config.lr} | "
              f"Scheduler: {self.config.scheduler}")
        print(f"  Batch Size: {self.config.batch_size} | "
              f"Grad Clip: {self.config.grad_clip} | "
              f"AMP: {self.config.use_amp and self.device.type == 'cuda'}")
        print(f"  Physics Warmup: {self.config.warmup_epochs} epochs | "
              f"Early Stopping: patience={self.config.patience}")
        print("=" * 70)

        total_start = time.time()

        for epoch in range(start_epoch, self.config.epochs):
            epoch_start = time.time()

            # Physics loss 가중치 (curriculum learning)
            lambdas = self.physics_scheduler.get_lambdas(epoch)

            # --- 학습 ---
            train_metrics = self._train_one_epoch(
                train_loader, lambdas, epoch
            )

            # --- 검증 ---
            val_metrics = self._validate(val_loader, lambdas)

            # --- 학습률 스케줄러 ---
            current_lr = self.optimizer.param_groups[0]["lr"]
            if self.config.scheduler == "cosine":
                self.scheduler_obj.step()
            elif self.config.scheduler == "plateau":
                self.scheduler_obj.step(val_metrics["total"])

            epoch_time = time.time() - epoch_start

            # --- 이력 기록 ---
            self.history.train_loss.append(train_metrics["total"])
            self.history.val_loss.append(val_metrics["total"])
            self.history.train_data_loss.append(train_metrics["data"])
            self.history.val_data_loss.append(val_metrics["data"])
            self.history.train_nh_loss.append(train_metrics["nh"])
            self.history.val_nh_loss.append(val_metrics["nh"])
            self.history.train_mag_loss.append(train_metrics["mag"])
            self.history.val_mag_loss.append(val_metrics["mag"])
            self.history.train_quat_loss.append(train_metrics["quat_norm"])
            self.history.val_quat_loss.append(val_metrics["quat_norm"])
            self.history.train_pos_mse.append(train_metrics["pos_mse"])
            self.history.val_pos_mse.append(val_metrics["pos_mse"])
            self.history.train_quat_mse.append(train_metrics["quat_mse"])
            self.history.val_quat_mse.append(val_metrics["quat_mse"])
            self.history.learning_rates.append(current_lr)
            self.history.epoch_times.append(epoch_time)
            self.history.lambda_nh_history.append(lambdas["lambda_nh"])
            self.history.lambda_mag_history.append(lambdas["lambda_mag"])
            self.history.lambda_quat_history.append(lambdas["lambda_quat"])

            # --- 에폭 로그 ---
            improved = self.early_stopping.step(val_metrics["total"], epoch)
            marker = " *" if improved else ""

            print(f"Epoch {epoch:3d}/{self.config.epochs} | "
                  f"Train: {train_metrics['total']:.6f} | "
                  f"Val: {val_metrics['total']:.6f} | "
                  f"LR: {current_lr:.2e} | "
                  f"Time: {epoch_time:.1f}s{marker}")

            if epoch % 20 == 0 or improved:
                print(f"  [Detail] data={val_metrics['data']:.4f} "
                      f"nh={val_metrics['nh']:.4f} "
                      f"mag={val_metrics['mag']:.6f} "
                      f"quat={val_metrics['quat_norm']:.4f} | "
                      f"pos_mse={val_metrics['pos_mse']:.6f} "
                      f"quat_mse={val_metrics['quat_mse']:.6f}")
                print(f"  [Lambda] nh={lambdas['lambda_nh']:.4f} "
                      f"mag={lambdas['lambda_mag']:.5f} "
                      f"quat={lambdas['lambda_quat']:.4f}")

            # --- Best model 저장 ---
            if improved:
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                self.save_checkpoint(
                    epoch, val_metrics["total"],
                    str(self.save_dir / "best_model.pt"),
                )

            # --- 정기 체크포인트 ---
            if (epoch + 1) % 50 == 0:
                self.save_checkpoint(
                    epoch, val_metrics["total"],
                    str(self.save_dir / f"checkpoint_epoch_{epoch + 1}.pt"),
                )

            # --- 학습 곡선 갱신 ---
            if (epoch + 1) % self.config.plot_every == 0:
                self.plot_training_curves(save=True)

            # --- 조기 종료 확인 ---
            if self.early_stopping.should_stop:
                break

        total_time = time.time() - total_start

        # --- 최종 결과 ---
        print("\n" + "=" * 70)
        print("학습 완료")
        print("=" * 70)
        print(f"  총 소요 시간: {total_time:.1f}s "
              f"({total_time / 60:.1f}min)")
        print(f"  최적 에폭: {self.early_stopping.best_epoch}")
        print(f"  최적 Val Loss: {self.early_stopping.best_loss:.6f}")
        print(f"  총 에폭 수: {len(self.history.train_loss)}")

        # Best model 복원
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print("  [모델] Best 가중치 복원 완료")

        # 최종 저장
        self.save_checkpoint(
            self.early_stopping.best_epoch,
            self.early_stopping.best_loss,
            str(self.save_dir / "final_best_model.pt"),
        )
        self.history.save(str(self.save_dir / "history.json"))
        self.plot_training_curves(save=True)
        print(f"\n  산출물 저장 경로: {self.save_dir}")

        return self.history

    # --------------------------------------------------------
    # 체크포인트 관리
    # --------------------------------------------------------

    def save_checkpoint(
        self,
        epoch: int,
        val_loss: float,
        path: str,
    ) -> None:
        """학습 상태를 체크포인트로 저장한다."""
        checkpoint = {
            "epoch": epoch,
            "val_loss": val_loss,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config.to_dict(),
        }
        if self.scheduler_obj is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler_obj.state_dict()
        if self.scaler_amp is not None:
            checkpoint["amp_scaler_state_dict"] = self.scaler_amp.state_dict()
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str) -> int:
        """체크포인트에서 학습 상태를 복원한다.

        Returns:
            다음 시작 에폭 번호
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if "scheduler_state_dict" in checkpoint and self.scheduler_obj is not None:
            self.scheduler_obj.load_state_dict(checkpoint["scheduler_state_dict"])
        if "amp_scaler_state_dict" in checkpoint and self.scaler_amp is not None:
            self.scaler_amp.load_state_dict(checkpoint["amp_scaler_state_dict"])

        epoch = checkpoint["epoch"]
        val_loss = checkpoint["val_loss"]
        print(f"[체크포인트] 로드: {path}")
        print(f"  에폭: {epoch}, Val Loss: {val_loss:.6f}")
        return epoch + 1

    # --------------------------------------------------------
    # 시각화
    # --------------------------------------------------------

    def plot_training_curves(self, save: bool = True) -> None:
        """학습 곡선을 시각화한다."""
        if len(self.history.train_loss) == 0:
            return

        epochs = range(1, len(self.history.train_loss) + 1)

        fig, axes = plt.subplots(2, 3, figsize=(20, 10))

        # (0,0) Total Loss
        axes[0, 0].plot(epochs, self.history.train_loss, label="Train", alpha=0.8)
        axes[0, 0].plot(epochs, self.history.val_loss, label="Val", alpha=0.8)
        axes[0, 0].set_title("Total Loss")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].legend()
        axes[0, 0].set_yscale("log")
        axes[0, 0].grid(True, alpha=0.3)

        # (0,1) Data Loss
        axes[0, 1].plot(epochs, self.history.train_data_loss, label="Train", alpha=0.8)
        axes[0, 1].plot(epochs, self.history.val_data_loss, label="Val", alpha=0.8)
        axes[0, 1].set_title("Data Loss")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].legend()
        axes[0, 1].set_yscale("log")
        axes[0, 1].grid(True, alpha=0.3)

        # (0,2) Position / Quaternion MSE
        axes[0, 2].plot(epochs, self.history.val_pos_mse, label="Pos MSE", alpha=0.8)
        axes[0, 2].plot(epochs, self.history.val_quat_mse, label="Quat MSE", alpha=0.8)
        axes[0, 2].set_title("Validation Component MSE")
        axes[0, 2].set_xlabel("Epoch")
        axes[0, 2].legend()
        axes[0, 2].set_yscale("log")
        axes[0, 2].grid(True, alpha=0.3)

        # (1,0) Physics Losses
        axes[1, 0].plot(epochs, self.history.val_nh_loss, label="NH", alpha=0.8)
        axes[1, 0].plot(epochs, self.history.val_mag_loss, label="Mag", alpha=0.8)
        axes[1, 0].plot(epochs, self.history.val_quat_loss, label="Quat Norm", alpha=0.8)
        axes[1, 0].set_title("Validation Physics Losses (raw)")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].legend()
        axes[1, 0].set_yscale("log")
        axes[1, 0].grid(True, alpha=0.3)

        # (1,1) Learning Rate
        axes[1, 1].plot(epochs, self.history.learning_rates, color="green", alpha=0.8)
        axes[1, 1].set_title("Learning Rate")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("LR")
        axes[1, 1].set_yscale("log")
        axes[1, 1].grid(True, alpha=0.3)

        # (1,2) Lambda Schedule (Curriculum)
        axes[1, 2].plot(epochs, self.history.lambda_nh_history,
                        label="lambda_nh", alpha=0.8)
        axes[1, 2].plot(epochs, self.history.lambda_mag_history,
                        label="lambda_mag", alpha=0.8)
        axes[1, 2].plot(epochs, self.history.lambda_quat_history,
                        label="lambda_quat", alpha=0.8)
        axes[1, 2].set_title("Physics Lambda Schedule")
        axes[1, 2].set_xlabel("Epoch")
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)

        plt.suptitle(
            f"Training Curves -- {self.config.experiment_name}",
            fontsize=14, fontweight="bold",
        )
        plt.tight_layout()

        if save:
            path = str(self.save_dir / "training_curves.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()

    # --------------------------------------------------------
    # 테스트 평가
    # --------------------------------------------------------

    @torch.no_grad()
    def evaluate(
        self,
        test_loader: DataLoader,
    ) -> Dict[str, float]:
        """테스트 데이터에 대한 최종 평가를 수행한다.

        PhysicsLossScheduler의 최종 lambda 값(warmup 완료 후)을 사용한다.

        Returns:
            테스트 메트릭 딕셔너리
        """
        lambdas = self.physics_scheduler.get_lambdas(self.config.epochs)
        metrics = self._validate(test_loader, lambdas)

        print("\n" + "=" * 50)
        print("테스트 평가 결과")
        print("=" * 50)
        for key, val in metrics.items():
            print(f"  {key:12s}: {val:.6f}")

        return metrics


# ============================================================
# 5. 유틸리티: 결과 요약 출력
# ============================================================

def print_summary(config: TrainingConfig, history: TrainingHistory) -> None:
    """학습 결과를 요약 출력한다."""
    n_epochs = len(history.train_loss)
    best_idx = int(np.argmin(history.val_loss))

    print("\n" + "=" * 60)
    print("학습 결과 요약")
    print("=" * 60)
    print(f"  실험명: {config.experiment_name}")
    print(f"  모델: {config.model_type} "
          f"(hidden={config.hidden_dim}, blocks={config.num_blocks})")
    print(f"  옵티마이저: {config.optimizer} (lr={config.lr})")
    print(f"  스케줄러: {config.scheduler}")
    print(f"  에폭: {n_epochs}/{config.epochs}")
    print(f"  최적 에폭: {best_idx + 1}")
    print(f"  최적 Val Loss: {history.val_loss[best_idx]:.6f}")
    print(f"    - Data Loss: {history.val_data_loss[best_idx]:.6f}")
    print(f"    - NH Loss: {history.val_nh_loss[best_idx]:.6f}")
    print(f"    - Mag Loss: {history.val_mag_loss[best_idx]:.6f}")
    print(f"    - Quat Norm Loss: {history.val_quat_loss[best_idx]:.6f}")
    print(f"    - Pos MSE: {history.val_pos_mse[best_idx]:.6f}")
    print(f"    - Quat MSE: {history.val_quat_mse[best_idx]:.6f}")
    print(f"  총 소요 시간: {sum(history.epoch_times):.1f}s "
          f"({sum(history.epoch_times) / 60:.1f}min)")
    print(f"  평균 에폭 시간: {np.mean(history.epoch_times):.2f}s")


# ============================================================
# 6. main 함수 (Colab 실행용)
# ============================================================

def main():
    """Colab에서 바로 실행 가능한 메인 함수.

    사용법:
        1. data_pipeline.py, model.py, train.py를 Colab에 업로드
        2. !python train.py
        또는
        3. 셀에서: from train import main; main()
    """
    # --- 설정 ---
    config = TrainingConfig(
        # 모델
        model_type="pinn",
        hidden_dim=256,
        num_blocks=2,
        dropout=0.1,
        # 최적화
        lr=1e-3,
        weight_decay=1e-4,
        optimizer="adamw",
        # 학습
        epochs=300,
        batch_size=256,
        grad_clip=1.0,
        # 스케줄러
        scheduler="cosine",
        # 조기 종료
        patience=30,
        # Physics Loss
        w_pos=1.0,
        w_quat=5.0,
        lambda_nh=0.1,
        lambda_mag=0.01,
        lambda_quat=1.0,
        warmup_epochs=50,
        # 재현성
        seed=42,
        # AMP
        use_amp=True,
        # 저장
        save_dir="./checkpoints",
        experiment_name="pinn_imu_v1",
    )

    # --- 시드 고정 ---
    set_seed(config.seed)

    # --- 데이터 파이프라인 ---
    from data_pipeline import load_csv_colab, run_pipeline

    print(">>> 데이터 로딩")
    imu_df, odom_df = load_csv_colab()

    print("\n>>> 데이터 파이프라인 실행")
    pipeline_result = run_pipeline(
        imu_df, odom_df,
        batch_size=config.batch_size,
        run_eda_flag=True,
    )

    train_loader = pipeline_result["train_loader"]
    val_loader = pipeline_result["val_loader"]
    test_loader = pipeline_result["test_loader"]
    scaler_y = pipeline_result["scaler_y"]

    # --- 학습 ---
    trainer = Trainer(config)
    history = trainer.fit(train_loader, val_loader, scaler_y)

    # --- 테스트 평가 ---
    test_metrics = trainer.evaluate(test_loader)

    # --- 결과 요약 ---
    print_summary(config, history)

    return trainer, history, test_metrics


if __name__ == "__main__":
    main()
