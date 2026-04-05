# 학습 설정 및 실험 추적

## 실험 추적 설정
- 플랫폼: **Lightweight (JSON + matplotlib)** -- Colab 환경에 최적화
  - 외부 의존성 없이 JSON 파일로 메트릭 기록
  - matplotlib 기반 학습 곡선 자동 생성
- 프로젝트명: `pinn_imu`
- 실험명 규칙: `pinn_imu_v{버전}` (예: `pinn_imu_v1`)
- 로깅 항목:
  - 메트릭: total_loss, data_loss, pos_mse, quat_mse, nh_loss, mag_loss, quat_norm_loss, learning_rate
  - 파라미터: 전체 TrainingConfig (JSON 직렬화)
  - 아티팩트: best_model.pt, training_curves.png, history.json, config.json

## 학습 전략

### Curriculum Learning 기반 Physics Loss 스케줄링
PINN 모델의 핵심 학습 전략은 **curriculum learning**이다.

1. **초기 단계 (0 ~ warmup_epochs)**: Data loss 위주 학습
   - Physics loss 가중치를 0에서 선형적으로 증가
   - 네트워크가 먼저 데이터 분포를 학습
2. **후기 단계 (warmup_epochs ~)**: Physics 제약 본격 적용
   - Non-holonomic, magnitude, quaternion norm 제약이 최종값에 도달
   - 물리적으로 타당한 예측으로 정제

### Gyroscope Trust Priority
- 자세(quaternion) loss에 높은 가중치(w_quat=5.0) 부여
- IMU 자이로스코프의 높은 신뢰성을 반영
- 위치 추정보다 자세 추정의 정확도를 우선시

## 학습 설정

| 항목 | 값 | 비고 |
|------|-----|------|
| Optimizer | AdamW | weight decay 분리로 정규화 효과 향상 |
| Learning Rate | 1e-3 | |
| Weight Decay | 1e-4 | |
| LR Scheduler | CosineAnnealingLR | eta_min=1e-6 |
| Batch Size | 256 | Colab GPU 메모리 고려 |
| Epochs (max) | 300 | |
| Early Stopping | patience=30 | monitor=val_total_loss |
| Gradient Clipping | max_norm=1.0 | Physics loss 발산 방지 |
| Mixed Precision | True (GPU only) | torch.amp.autocast 사용 |

### Physics Loss 가중치

| 항목 | 가중치 | 설명 |
|------|--------|------|
| w_pos | 1.0 | 위치 데이터 loss 가중치 |
| w_quat | 5.0 | 자세 데이터 loss 가중치 (gyro trust) |
| lambda_nh | 0.1 | Non-holonomic constraint |
| lambda_mag | 0.01 | Magnitude regularization |
| lambda_quat | 1.0 | Quaternion unit norm |
| warmup_epochs | 50 | Physics loss 워밍업 기간 |

### Physics 제약 파라미터

| 항목 | 값 | 설명 |
|------|-----|------|
| max_speed | 1.5 m/s | Agile Scout 최대 속도 |
| max_omega | 1.0 rad/s | 최대 각속도 |
| dt_nominal | 0.02 s | 50 Hz IMU 기준 |

## 재현성 설정
- Random Seed: 42
- `torch.backends.cudnn.deterministic`: True
- `torch.backends.cudnn.benchmark`: False
- `os.environ["PYTHONHASHSEED"]`: "42"
- `random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`
- `torch.cuda.manual_seed_all(42)`
- 환경 기록: config.json에 전체 하이퍼파라미터 저장

## 체크포인트 전략
- 저장 조건:
  - **Best model**: val_total_loss가 이전 최저값보다 낮을 때 저장
  - **정기 저장**: 매 50 에폭마다 체크포인트 저장
  - **최종 저장**: 학습 완료 시 best 가중치를 복원하여 저장
- 저장 경로: `./checkpoints/{experiment_name}/`
- 저장 내용: model_state_dict, optimizer_state_dict, scheduler_state_dict, amp_scaler_state_dict, epoch, val_loss, config
- 학습 재개: `Trainer.fit(resume_path="path/to/checkpoint.pt")`로 이전 상태에서 재개 가능

## 하이퍼파라미터 튜닝

현재 버전은 수동 튜닝을 기본으로 하되, TrainingConfig dataclass를 통해 모든 하이퍼파라미터를 한 곳에서 관리하여 실험 비교를 용이하게 한다.

### 권장 탐색 범위
향후 Optuna 통합 시 아래 범위를 탐색할 수 있다:

| 파라미터 | 탐색 범위 | 스케일 |
|----------|----------|--------|
| lr | [1e-4, 1e-2] | log |
| hidden_dim | {128, 256, 512} | categorical |
| num_blocks | {1, 2, 3} | categorical |
| dropout | [0.0, 0.3] | uniform |
| lambda_nh | [0.01, 1.0] | log |
| lambda_quat | [0.1, 5.0] | log |
| warmup_epochs | {20, 50, 100} | categorical |
| batch_size | {128, 256, 512} | categorical |

## 학습 스크립트

### 파일 구조
```
experiment_code/
  data_pipeline.py   -- 데이터 전처리 파이프라인
  model.py           -- PINN 모델 및 Physics Loss
  train.py           -- 학습 스크립트 (본 문서의 구현)
```

### 핵심 클래스/함수
- `TrainingConfig` (dataclass): 모든 하이퍼파라미터를 관리. JSON 직렬화/역직렬화 지원.
- `TrainingHistory` (dataclass): 에폭별 train/val 메트릭을 기록.
- `EarlyStopping`: patience 기반 조기 종료. val_loss 모니터링.
- `Trainer`: 학습의 전체 흐름을 관리하는 핵심 클래스.
  - `fit()`: 전체 학습 루프 (학습/검증/체크포인트/시각화)
  - `evaluate()`: 테스트 데이터 최종 평가
  - `save_checkpoint()` / `load_checkpoint()`: 체크포인트 관리
  - `plot_training_curves()`: 6개 패널의 학습 곡선 시각화
- `set_seed()`: 전체 난수 시드 고정
- `main()`: Colab에서 바로 실행 가능한 진입점

### Colab 실행 방법
```python
# 방법 1: 직접 실행
!python train.py

# 방법 2: 셀에서 호출
from train import main
trainer, history, test_metrics = main()

# 방법 3: 커스텀 설정
from train import Trainer, TrainingConfig, set_seed
from data_pipeline import load_csv_colab, run_pipeline

config = TrainingConfig(lr=5e-4, epochs=200, patience=20)
set_seed(config.seed)

imu_df, odom_df = load_csv_colab()
result = run_pipeline(imu_df, odom_df, batch_size=config.batch_size)

trainer = Trainer(config)
history = trainer.fit(
    result["train_loader"],
    result["val_loader"],
    result["scaler_y"],
)
test_metrics = trainer.evaluate(result["test_loader"])
```

## 인프라 요구사항

| 리소스 | 최소 | 권장 |
|--------|------|------|
| GPU | - (CPU 가능) | NVIDIA T4 (Colab 무료) |
| VRAM | 2 GB | 4+ GB |
| RAM | 8 GB | 12+ GB (Colab 기본) |
| Storage | 500 MB | 1 GB |

- Colab 무료 티어(T4 GPU)에서 충분히 실행 가능
- CPU 환경에서도 동작하나 학습 시간이 길어짐 (AMP 자동 비활성화)
- Mixed Precision(AMP)으로 VRAM 사용량 약 30-40% 절감

## 학습 모니터링

### 실시간 출력
- 에폭별: total loss(train/val), learning rate, 소요 시간
- 20 에폭마다: 개별 loss 항목 상세 출력, lambda 스케줄 현황
- 조기 종료 시: 최적 에폭 및 최적 val_loss 출력

### 시각화 (training_curves.png)
6개 패널의 학습 곡선이 자동 생성된다:
1. **Total Loss**: train/val 총 loss (log scale)
2. **Data Loss**: train/val 데이터 loss (log scale)
3. **Component MSE**: val pos_mse / quat_mse (log scale)
4. **Physics Losses**: val nh / mag / quat_norm (raw, log scale)
5. **Learning Rate**: 스케줄러에 따른 LR 변화
6. **Lambda Schedule**: curriculum learning 가중치 변화

## 평가분석가 전달 사항

평가분석가에게 다음 산출물을 전달한다:

1. **최적 모델 체크포인트**: `checkpoints/{experiment_name}/final_best_model.pt`
2. **학습 이력**: `checkpoints/{experiment_name}/history.json`
   - 에폭별 train/val loss (total, data, nh, mag, quat_norm, pos_mse, quat_mse)
   - learning rate, epoch time, lambda schedule
3. **학습 곡선**: `checkpoints/{experiment_name}/training_curves.png`
4. **학습 설정**: `checkpoints/{experiment_name}/config.json`
5. **Trainer 객체**: `trainer.model` (best 가중치 복원 상태)
6. **테스트 메트릭**: `test_metrics` dict (evaluate() 반환값)

### 평가 시 필요한 정보
- `scaler_y` (data_pipeline에서 반환): 역정규화에 필요
- `test_loader` (data_pipeline에서 반환): 테스트 데이터
- 모델 입출력: 입력 7차원 (wx,wy,wz,ax,ay,az,dt), 출력 7차원 (dx,dy,dz,dqx,dqy,dqz,dqw)
- 출력은 정규화된 공간이므로 scaler_y.inverse_transform()으로 실제 단위 변환 필요

## 에러 핸들링

### GPU 미사용 환경
- AMP(Mixed Precision) 자동 비활성화
- CPU로 폴백하여 학습 진행
- 소규모 데이터로 먼저 검증 권장

### 학습 발산 시 대응
1. **Learning Rate 감소**: lr을 1e-4 또는 5e-5로 조정
2. **Gradient Clipping 강화**: grad_clip을 0.5로 축소
3. **Physics Loss 가중치 축소**: lambda 값을 절반으로 줄임
4. **Warmup 기간 확대**: warmup_epochs를 100으로 증가
5. **Batch Size 증가**: 256 -> 512로 그래디언트 안정화
