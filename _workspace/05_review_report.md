# 실험 리뷰 보고서

## 종합 평가
- **실험 품질**: 보완 필요
- **총평**: 전체적으로 잘 설계된 PINN 기반 IMU 관성항법 실험이며, 데이터 파이프라인에서 평가까지 일관된 구조를 갖추고 있다. 다만 문서 간 하이퍼파라미터 불일치(3건)가 있으며, 쿼터니언 정규화 관련 물리적 정합성 이슈와 통계적 유의성 검증 부재가 보완되어야 한다.

---

## 1. 실험 개요

### 프로젝트 목표
GPS 불가 환경에서 Agile Scout 로봇(non-holonomic 4WD skid-steer)의 IMU 센서 데이터만으로 위치 및 자세를 추정하는 PINN surrogate 모델 개발.

### 접근법 요약
- **입력**: IMU 6축 (wx, wy, wz, ax, ay, az) + dt = 7차원
- **출력**: 상대 위치/자세 변화량 (dx, dy, dz, dqx, dqy, dqz, dqw) = 7차원
- **모델**: Dual-Head MLP (위치 헤드 + 쿼터니언 헤드) + Residual Blocks
- **Physics Loss**: Non-holonomic 제약, Magnitude 정규화, 쿼터니언 단위 노름, Gyro Trust Priority
- **Baseline**: Linear Regression + Naive Dead Reckoning (IMU 2중 적분)

---

## 2. 산출물 목록

| 파일 | 역할 | 상태 |
|------|------|------|
| `00_input.md` | 문제 정의, 데이터 스펙, 제약 조건 | 완료 |
| `01_data_preparation.md` | 데이터 전처리 파이프라인 설계 | 완료 |
| `02_model_design.md` | 모델 아키텍처 및 Physics Loss 설계 | 완료 |
| `03_training_config.md` | 학습 설정 및 실험 추적 | 완료 |
| `04_evaluation_report.md` | 평가 메트릭 정의 및 보고서 템플릿 | 완료 (실측값 미기입 -- 실행 후 갱신 필요) |
| `data_pipeline.py` | 데이터 전처리 파이프라인 구현 | 완료 |
| `model.py` | PINN 모델 및 Physics Loss 구현 | 완료 |
| `train.py` | 학습 루프 및 체크포인트 관리 | 완료 |
| `evaluate.py` | 종합 평가 및 시각화 | 완료 |

---

## 3. 발견 사항

### 필수 수정 (Critical)

#### C-1. lambda_quat 기본값 불일치 (문서 vs 코드)

- **위치**: `02_model_design.md` 라인 178 vs `model.py` 라인 276 vs `train.py` 라인 100 vs `03_training_config.md` 라인 53
- **현재**:
  - `02_model_design.md`: lambda_quat 기본값 = **0.1** (하이퍼파라미터 탐색 공간 표)
  - `model.py` PhysicsLossConfig: lambda_quat = **0.1**
  - `train.py` TrainingConfig: lambda_quat = **1.0**
  - `03_training_config.md`: lambda_quat = **1.0**
  - `04_evaluation_report.md`: lambda_quat = **1.0**
- **영향**: `train.py`의 `_build_criterion()`에서 `PhysicsLossConfig`를 생성할 때 `TrainingConfig`의 lambda_quat=1.0을 전달하므로, 실제 학습 시에는 1.0이 사용된다. 따라서 실행 결과에는 영향이 없으나, `model.py`의 기본값(0.1)과 불일치하여 코드만 읽는 사용자가 혼란을 겪을 수 있다.
- **제안**: `model.py`의 `PhysicsLossConfig.lambda_quat` 기본값을 1.0으로 통일하거나, `02_model_design.md`의 기본값 표를 1.0으로 수정하여 일관성을 확보할 것.

#### C-2. Early Stopping patience 불일치 (모델 설계 문서 vs 실제 코드)

- **위치**: `02_model_design.md` 라인 196, 238 vs `train.py` 라인 92 vs `03_training_config.md` 라인 41
- **현재**:
  - `02_model_design.md`: patience = **15**
  - `train.py` TrainingConfig: patience = **30**
  - `03_training_config.md`: patience = **30**
- **영향**: 실제 학습 시 patience=30이 사용되므로 실행에는 문제가 없으나, `02_model_design.md`를 참조하는 사용자가 잘못된 값을 전달할 수 있다.
- **제안**: `02_model_design.md`의 patience를 30으로 수정.

#### C-3. warmup_epochs 기본값 불일치 (모델 설계 문서 vs 학습 설정)

- **위치**: `02_model_design.md` 라인 207, 236 vs `train.py` 라인 101 vs `03_training_config.md` 라인 54
- **현재**:
  - `02_model_design.md`: warmup_epochs = **20**
  - `model.py` PhysicsLossScheduler 기본값: warmup_epochs = **20**
  - `train.py` TrainingConfig: warmup_epochs = **50**
  - `03_training_config.md`: warmup_epochs = **50**
- **영향**: `train.py`의 `_build_physics_scheduler()`에서 `self.config.warmup_epochs`(=50)를 명시적으로 전달하므로 실행에는 문제 없다. 그러나 `model.py`의 기본값(20)과 불일치.
- **제안**: `model.py`의 `PhysicsLossScheduler.__init__` 기본값을 50으로 변경하거나, `02_model_design.md`를 50으로 수정하여 일관성 확보.

### 권고 수정 (Recommended)

#### R-1. 쿼터니언 정규화 후 역정규화 시 노름 왜곡

- **위치**: `model.py` PhysicsLoss.quaternion_norm_loss, `evaluate.py` 전반
- **현재**: 모델 출력단에서 L2 normalize를 적용하여 단위 쿼터니언을 보장하지만, 출력이 StandardScaler로 정규화된 공간에서 학습된다. 역정규화 후 쿼터니언 노름이 1에서 벗어날 수 있다.
- **영향**: 궤적 복원 시 자세 추정의 정확도가 약간 저하될 수 있다. `evaluate.py`에서 `_quat_normalize_np`를 적용하고 있어 평가 시에는 보정되지만, 실시간 추론 시에는 이 보정이 누락될 수 있다.
- **제안**: (1) 역정규화 후 쿼터니언 재정규화를 명시적으로 수행하는 유틸리티 함수 추가. (2) 추론 파이프라인에 자동 포함.

#### R-2. Non-Holonomic Loss에서 현재 자세 근사의 한계

- **위치**: `model.py` 라인 360-398
- **현재**: 단일 스텝 예측에서 누적 자세(현재 orientation)를 알 수 없으므로, 예측된 상대 쿼터니언(dq)을 회전으로 사용하여 world frame 변위를 body frame으로 변환한다.
- **영향**: dq는 identity에 가까운 작은 회전이므로 `R^T * dx`가 거의 dx와 동일하다. 즉, 실질적으로 "world frame에서의 dy, dz가 0에 가까워야 한다"는 제약이 되며, 로봇이 회전한 상태에서는 world frame의 dy가 0이 아니더라도 body frame의 lateral 속도는 0일 수 있다. 이 근사는 학습 데이터에서 GT 쿼터니언의 누적 자세를 알고 있으므로, 이를 활용하는 것이 더 정확하다.
- **제안**: 학습 시 배치에 누적 자세 정보를 함께 전달하는 옵션 추가를 고려. 현재 구현도 soft constraint로서 유효하나, 회전이 큰 구간에서 NH loss의 효과가 감소할 수 있음을 문서에 명시.

#### R-3. Baseline 모델의 공정한 비교 부족

- **위치**: `evaluate.py` 라인 1391-1419
- **현재**: Baseline 체크포인트가 없으면 Linear 모델을 20 에폭만 빠르게 학습하여 비교한다.
- **영향**: PINN이 300 에폭(+ early stopping)으로 학습되는 것에 비해 baseline이 20 에폭만 학습되면, 비교가 PINN에 유리하게 편향된다. 또한 baseline에는 physics loss가 적용되지 않으므로 순수 MSE만 사용하는데, 이는 의도된 설계이지만 문서에 명시되어 있지 않다.
- **제안**: (1) Baseline 학습 에폭을 100 이상으로 증가하거나, early stopping을 적용. (2) Baseline 학습 조건을 평가 보고서에 명시.

#### R-4. 통계적 유의성 검증 미구현

- **위치**: `04_evaluation_report.md` 섹션 11 vs `evaluate.py` 전체
- **현재**: 평가 보고서에서 복수 시드 실험과 Wilcoxon signed-rank test를 권장하고 있으나, `evaluate.py`에 구현되어 있지 않다. 단일 시드(42)의 단일 실행 결과만 보고된다.
- **영향**: 결과의 통계적 신뢰도를 판단하기 어렵다.
- **제안**: (1) 최소 3개 시드(42, 43, 44)로 학습/평가를 반복하는 래퍼 함수 추가. (2) mean +/- std 형태로 결과 보고. (3) 현 단계에서는 문서에 "단일 시드 결과이며 통계적 유의성 검증은 후속 실험에서 수행"임을 명시.

#### R-5. ZUPT 필터링이 분할 전에 수행되어 시간 불연속 발생 가능

- **위치**: `data_pipeline.py` 라인 710-712, `01_data_preparation.md`
- **현재**: ZUPT 필터링으로 정지 구간을 제거한 후 시간 순서로 분할한다. 문서에서도 "ZUPT 필터링은 분할 이전에 수행"이라고 명시되어 있다.
- **영향**: 정지 구간 제거 후 데이터가 시간적으로 불연속이 될 수 있다. 궤적 복원 시 이 불연속 구간에서 누적 오차가 발생할 수 있다. `evaluate.py`의 궤적 복원은 연속적으로 누적하므로, 정지 구간이 제거된 상태에서의 "연속 궤적"은 실제 로봇 궤적과 다를 수 있다.
- **제안**: (1) 궤적 복원 평가 시 ZUPT 구간을 별도 처리(정지 시 변화량=0으로 채우거나, 세그먼트 단위로 복원). (2) 현재 방식의 한계를 문서에 명시.

#### R-6. 데이터 파이프라인의 num_workers 하드코딩

- **위치**: `data_pipeline.py` 라인 752
- **현재**: `num_workers=2`가 하드코딩되어 있다.
- **영향**: Windows 환경에서 `num_workers > 0`일 때 `multiprocessing` 관련 에러가 발생할 수 있다. Colab(Linux)에서는 문제없지만, 로컬 Windows 테스트 시 문제가 될 수 있다.
- **제안**: `run_pipeline()`에 `num_workers` 파라미터를 추가하거나, OS를 감지하여 Windows에서는 0으로 설정.

### 참고 사항 (Informational)

#### I-1. 쿼터니언 Convention 일관성 확인

- **결과**: 모든 코드(data_pipeline.py, model.py, evaluate.py)에서 [qx, qy, qz, qw] 순서의 Hamilton convention을 일관되게 사용하고 있다. 쿼터니언 곱셈 공식도 세 파일 모두 동일하다. **일관성 확인 완료**.

#### I-2. 쿼터니언 헤드 bias 초기화

- **위치**: `model.py` 라인 206-209
- **현재**: 쿼터니언 헤드의 마지막 레이어 bias를 [0, 0, 0, 1] (identity rotation)로 초기화한다.
- **평가**: 정규화된 출력 공간에서의 bias이므로 정확히 identity는 아니지만, 학습 초기에 작은 회전을 예측하도록 유도하는 효과가 있어 물리적으로 합리적이다.

#### I-3. Mixed Precision과 Physics Loss 호환성

- **위치**: `train.py` 라인 381-394
- **현재**: AMP(Mixed Precision)가 활성화된 상태에서 physics loss가 계산된다. Physics loss 내부에서 역정규화, 쿼터니언 -> 회전행렬 변환 등 정밀도에 민감한 연산이 수행된다.
- **평가**: PyTorch의 autocast는 일반적으로 matmul/conv에 float16을 적용하고, loss 계산은 float32를 유지한다. 현재 구현에서는 physics loss가 autocast 블록 내부에 있으므로, 역정규화/회전행렬 연산이 float16으로 수행될 수 있다. 학습 발산 시 이 부분을 점검할 필요가 있다.

#### I-4. CosineAnnealingLR vs CosineAnnealingWarmRestarts 차이

- **위치**: `02_model_design.md` 라인 234 vs `train.py` 라인 333
- **현재**: 모델 설계 문서에서는 `CosineAnnealingWarmRestarts(T_0=50, T_mult=2)` 또는 `ReduceLROnPlateau`를 권장하나, 실제 구현은 `CosineAnnealingLR`이다.
- **평가**: CosineAnnealingLR은 단조 감소하는 반면, WarmRestarts는 주기적으로 LR을 다시 올린다. 현재 구현(단조 감소)이 curriculum learning과 더 잘 맞으며, early stopping과의 조합도 자연스럽다. 의도적 설계 결정으로 판단.

#### I-5. Colab 파일 업로드 로직의 견고성

- **위치**: `data_pipeline.py` 라인 56
- **현재**: `[k for k in uploaded.keys() if "imu" in k.lower() or "IMU" in k]` -- 파일명에 "imu" 또는 "IMU"가 포함되어야 한다.
- **평가**: 사용자가 다른 이름으로 파일을 업로드하면 IndexError가 발생한다. 에러 메시지가 불친절할 수 있다.
- **제안**: try-except로 감싸고, 파일명을 직접 입력받는 폴백 로직 추가를 고려.

---

## 4. 코드 정합성 분석

### 데이터 <-> 모델 인터페이스

| 항목 | data_pipeline.py | model.py | 일치 |
|------|-----------------|----------|------|
| 입력 shape | (B, 7) [wx,wy,wz,ax,ay,az,dt] | input_dim=7 | OK |
| 출력 shape | (B, 7) [dx,dy,dz,dqx,dqy,dqz,dqw] | output=cat(pos[3], quat[4])=7 | OK |
| 입력 열 순서 | INPUT_COLS 리스트 참조 | 순서 무관 (dense layer) | OK |
| 출력 열 순서 | OUTPUT_COLS: [dx,dy,dz,dqx,dqy,dqz,dqw] | cat([pos(3), quat(4)]) = [dx,dy,dz,dqx,dqy,dqz,dqw] | OK |
| 정규화 | ScalerParams (mean, std) | PhysicsLoss가 scaler_y 수신 | OK |
| 데이터 타입 | float32 | float32 (PyTorch 기본) | OK |

### 모델 <-> 학습 인터페이스

| 항목 | model.py | train.py | 일치 |
|------|----------|----------|------|
| 모델 생성 | create_model() | _build_model()에서 호출 | OK |
| Loss 생성 | create_physics_loss(scaler_y, config) | _build_criterion(scaler_y)에서 호출 | OK |
| Physics 스케줄러 | PhysicsLossScheduler(config, warmup) | _build_physics_scheduler()에서 호출 | OK |
| scaler_y 전달 | PhysicsLoss.__init__에서 buffer 등록 | fit()에서 scaler_y 전달 | OK |
| lambdas dict | forward(pred, target, input_x, lambdas) | 학습 루프에서 lambdas 전달 | OK |
| loss_dict 키 | "total","data","pos_mse","quat_mse","nh","mag","quat_norm" | running dict에서 동일 키 사용 | OK |

### 학습 <-> 평가 인터페이스

| 항목 | train.py | evaluate.py | 일치 |
|------|----------|-------------|------|
| 체크포인트 저장 키 | model_state_dict, optimizer_state_dict, config, epoch, val_loss | checkpoint["model_state_dict"]로 로드 | OK |
| 모델 로드 | create_model()으로 생성 후 load_state_dict | 동일 패턴 | OK |
| scaler_y | pipeline_result["scaler_y"] | pipeline_result["scaler_y"] | OK |
| 역정규화 | ScalerParams.inverse_transform() | scaler_y.inverse_transform() | OK |
| config 호환 | TrainingConfig.save()/load() JSON | evaluate.py에서 TrainingConfig.load() 사용 | OK |

---

## 5. 물리적 타당성 검증

### Non-Holonomic 제약

| 항목 | 검증 결과 |
|------|---------|
| 제약 방향 | body frame y(lateral), z(vertical) 속도를 0으로 제약 -- Agile Scout에 적합 |
| 회전 행렬 변환 | Hamilton convention [qx,qy,qz,qw] -> 3x3 회전행렬, 수식 정확 |
| World->Body 변환 | R^T * dx -- body->world가 R이므로 R^T가 world->body, 정확 |
| Soft constraint | MSE 기반 penalty -- skid-steer의 미끄러짐을 허용하는 적절한 접근 |
| 한계점 | 상대 dq를 현재 자세로 근사 -- 큰 회전 시 부정확 (R-2 참조) |

### Magnitude 제약

| 항목 | 검증 결과 |
|------|---------|
| 최대 변위 | max_speed(1.5 m/s) * dt(0.02s) = 0.03m, 여유 1.5배 = 0.045m -- 합리적 |
| 최대 쿼터니언 변화 | sin(max_omega * dt / 2) = sin(0.01) = 0.01, 여유 1.5배 = 0.015 -- 합리적 |
| Penalty 방식 | ReLU(|val| - max)^2 -- soft penalty, 적절 |

### ZUPT 구현

| 항목 | 검증 결과 |
|------|---------|
| 판별 조건 | norm(omega) < 0.05 AND norm(accel - gravity) < 0.5 -- 합리적 임계값 |
| 중력 제거 | az에서 9.81을 빼고 norm 계산 -- 올바른 방법 |
| 처리 방식 | 정지 구간 제거 (학습에서 제외) -- PINN 학습 효율에 적합 |

### Gyro Trust Priority

| 항목 | 검증 결과 |
|------|---------|
| 구현 방식 | w_pos=1.0, w_quat=5.0으로 자세 loss에 5배 가중치 |
| 물리적 근거 | 자이로스코프 적분(1차)이 가속도계 적분(2차)보다 드리프트 적음 -- 타당 |
| 데이터 공간 | 정규화된 공간에서 적용 -- 스케일 차이를 보정한 상태이므로 적절 |

### 쿼터니언 상대 변환

| 항목 | 검증 결과 |
|------|---------|
| 공식 | dq = q_prev^{-1} * q_curr -- 올바른 상대 회전 계산 |
| 역쿼터니언 | q_inv = (-qx, -qy, -qz, qw) -- 단위 쿼터니언 역 = 켤레, 정확 |
| 보간 후 정규화 | 선형 보간 후 L2 normalize -- SLERP가 아닌 NLERP이지만, dt가 작으면 충분 |

### 궤적 복원 (evaluate.py)

| 항목 | 검증 결과 |
|------|---------|
| body->world 변환 | R(q[i]) @ delta_pos[i] -- 현재 자세의 회전행렬 사용, 정확 |
| 자세 갱신 | q[i+1] = q[i] * dq[i] -- Hamilton 곱셈, 정확 |
| 초기값 | GT 첫 값 사용 -- 공정한 비교를 위해 적절 |
| 재정규화 | 매 스텝 quat_normalize 적용 -- 누적 정밀도 유지 |

---

## 6. 재현성 평가

| 항목 | 상태 | 비고 |
|------|------|------|
| Random seed 고정 | OK | random, numpy, torch, cuda, cudnn, PYTHONHASHSEED 모두 설정 |
| 결정론적 연산 | OK | cudnn.deterministic=True, benchmark=False |
| 하이퍼파라미터 기록 | OK | TrainingConfig를 JSON으로 저장 |
| 학습 이력 기록 | OK | TrainingHistory를 JSON으로 저장 (에폭별 전체 메트릭) |
| 체크포인트 | OK | model_state_dict, optimizer_state_dict, scheduler_state_dict, amp_scaler 모두 저장 |
| 학습 재개 | OK | resume_path 옵션으로 이전 상태에서 재개 가능 |
| 데이터 분할 재현 | OK | 시간 순서 기반 분할이므로 동일 데이터면 동일 결과 |
| 환경 기록 | 부분적 | PyTorch/Python 버전, GPU 정보가 config에 포함되지 않음 |

**재현 가능 수준**: 높음. 동일 데이터와 코드로 동일한 결과를 재현할 수 있다. 다만 PyTorch 버전, CUDA 버전에 따른 미세한 차이가 발생할 수 있다.

---

## 7. 정합성 매트릭스

| 검증 항목 | 상태 | 비고 |
|----------|------|------|
| 데이터 <-> 모델 | OK | 입출력 shape, 열 순서, 데이터 타입 모두 일치 |
| 모델 <-> 학습 | OK | 인터페이스 정합, scaler_y 전달 경로 확인 |
| 학습 <-> 평가 | OK | 체크포인트 로드/저장 인터페이스 일치 |
| 재현 가능성 | OK | 시드, 결정론적 연산, 설정 저장 완비 |
| 데이터 누수 검증 | OK | 시간 순서 분할, train-only scaler fit, ZUPT 임계값은 도메인 지식 기반 |
| 문서-코드 일관성 | 주의 필요 | lambda_quat, patience, warmup_epochs 불일치 3건 (C-1, C-2, C-3) |
| 쿼터니언 Convention | OK | 모든 파일에서 [qx,qy,qz,qw] Hamilton convention 일관 |
| Physics 제약 타당성 | OK | NH, Magnitude, ZUPT, Gyro Trust 모두 물리적으로 합리적 |

---

## 8. 실험 결과 요약

| 모델 | 주요 메트릭 | 베이스라인 대비 | 통계적 유의성 |
|------|-----------|-------------|------------|
| PINNModel | 실행 후 기입 예정 | Linear Baseline, Naive DR 대비 비교 예정 | 단일 시드 -- 미검증 |
| Linear Baseline | 실행 후 기입 예정 | - | - |
| Naive DR | 실행 후 기입 예정 | - | - |

> 실측값은 evaluate.py의 main() 실행 후 evaluation_results/evaluation_summary.txt에서 확인 가능.

---

## 9. 강점

1. **체계적인 PINN 설계**: 4가지 physics loss(NH, Magnitude, Quat Norm, Gyro Trust)를 도메인 지식에 기반하여 설계하였으며, 각 제약의 물리적 근거가 명확하다.

2. **Curriculum Learning**: Physics loss 가중치를 점진적으로 증가시키는 전략으로 학습 안정성을 확보하였다.

3. **Dual-Head 아키텍처**: 위치(유클리드 공간)와 자세(SO(3) 회전군)의 본질적 차이를 반영한 구조적 설계가 우수하다.

4. **포괄적 평가 체계**: Step-wise 메트릭, 궤적 복원(ATE/RTE), Physics 위반 분석, Baseline 비교, 배포 준비도까지 다층적 평가를 구현하였다.

5. **재현성 보장**: 시드 고정, 결정론적 연산 설정, 전체 하이퍼파라미터 JSON 직렬화, 학습 이력 기록이 완비되어 있다.

6. **Colab 실행 편의성**: 파일 업로드 UI, 로컬 폴백, CPU/GPU 자동 감지, AMP 자동 비활성화 등 사용자 친화적 설계.

7. **Publication-quality 시각화**: 10종의 평가 그래프(궤적 2D/3D, 오차 시계열, 잔차, Q-Q Plot, Physics 위반 등)를 자동 생성한다.

8. **데이터 누수 방지**: 시간 순서 분할, train-only scaler fit, ZUPT 임계값의 도메인 지식 기반 사전 설정이 올바르게 구현되어 있다.

---

## 10. 개선 권고 (우선순위별)

### 즉시 수정 (실행 전)

1. **문서-코드 하이퍼파라미터 통일** (C-1, C-2, C-3): `model.py`의 PhysicsLossConfig.lambda_quat를 1.0으로, PhysicsLossScheduler의 warmup_epochs 기본값을 50으로 변경. `02_model_design.md`의 patience를 30으로 수정.

### 단기 개선 (현재 아키텍처 유지)

2. **역정규화 후 쿼터니언 재정규화** (R-1): 추론 파이프라인에 자동 포함하는 래퍼 함수 추가.
3. **Baseline 학습 조건 개선** (R-3): 학습 에폭 증가 또는 early stopping 적용, 조건 명시.
4. **환경 정보 기록** (재현성): config.json에 PyTorch/Python 버전, GPU 정보 추가.

### 중기 개선

5. **복수 시드 실험** (R-4): 최소 3개 시드로 결과의 안정성 확인.
6. **NH loss 개선** (R-2): 누적 자세 정보를 활용한 body frame 변환.
7. **ZUPT 구간의 궤적 복원 처리** (R-5): 정지 구간을 변화량=0으로 채워 연속 궤적 복원.

### 장기 개선

8. **시퀀스 모델**: LSTM/Transformer 기반으로 시간 의존성 포착.
9. **EKF 융합**: PINN 예측을 EKF의 관측 모델로 사용하여 드리프트 보정.
10. **다중 환경 데이터**: 다양한 주행 조건(실내/실외, 다양한 지면)에서의 일반화 검증.

---

## 11. Colab 실행 가이드

### 사전 준비

- Google Colab 접속 (https://colab.research.google.com)
- 런타임 유형: GPU (T4 권장)
- 필요 파일:
  - `data_pipeline.py`, `model.py`, `train.py`, `evaluate.py` (4개 코드 파일)
  - `IMU_raw.csv`, `Odom.csv` (2개 데이터 파일)

### 단계별 실행

**Step 1: 코드 파일 업로드**

```python
# Colab 셀에서 실행
from google.colab import files

# 4개 파일을 한 번에 업로드
uploaded = files.upload()
# data_pipeline.py, model.py, train.py, evaluate.py 선택
```

**Step 2: 데이터 전처리 + 모델 학습**

```python
# train.py의 main()이 데이터 로딩 -> 전처리 -> 학습 -> 테스트 평가를 모두 수행
from train import main as train_main

trainer, history, test_metrics = train_main()
# IMU_raw.csv와 Odom.csv 업로드 UI가 순서대로 표시됨
```

**Step 3: 종합 평가**

```python
from evaluate import main as eval_main

evaluator = eval_main(
    checkpoint_path="./checkpoints/pinn_imu_v1/best_model.pt",
    history_path="./checkpoints/pinn_imu_v1/history.json",
    config_path="./checkpoints/pinn_imu_v1/config.json",
    save_dir="./evaluation_results",
)
# 다시 IMU_raw.csv와 Odom.csv 업로드 필요 (데이터 파이프라인 재실행)
```

**Step 4: 결과 확인**

```python
# 수치 결과 확인
print(evaluator.results["stepwise"]["pos_rmse_total"])
print(evaluator.results["trajectory"]["ate_pos"])
print(evaluator.results["physics"]["nh_violation_rate"])

# 시각화 파일 다운로드
import os
for f in os.listdir("./evaluation_results"):
    if f.endswith(".png") or f.endswith(".txt"):
        files.download(f"./evaluation_results/{f}")
```

### 주의 사항

1. **데이터 업로드 순서**: IMU_raw.csv를 먼저, Odom.csv를 다음에 업로드한다. 파일명에 "imu" 또는 "odom"이 포함되어야 한다(대소문자 무관).
2. **GPU 런타임**: GPU를 사용하면 학습 시간이 약 5-10분(데이터 크기에 따라), CPU는 30분 이상 소요될 수 있다.
3. **evaluate.py 실행 시**: train.py와 동일한 데이터를 다시 업로드해야 한다. 동일 데이터를 사용해야 scaler 파라미터가 일치한다.
4. **메모리 부족 시**: batch_size를 128로 줄이거나, hidden_dim을 128로 줄인다.

### 커스텀 설정으로 실행

```python
from train import Trainer, TrainingConfig, set_seed
from data_pipeline import load_csv_colab, run_pipeline

# 설정 변경
config = TrainingConfig(
    lr=5e-4,           # 학습률 조정
    epochs=200,         # 에폭 수 조정
    hidden_dim=128,     # 경량 모델
    patience=20,        # 조기 종료
    warmup_epochs=30,   # Physics loss 워밍업
    batch_size=512,     # 배치 크기
)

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

---

## 12. 최종 판정

**실험 준비 상태: 조건부 실행 가능**

코드는 Colab에서 즉시 실행 가능하며, 데이터 파이프라인에서 평가까지의 전체 워크플로우가 완비되어 있다. 필수 수정 사항(C-1, C-2, C-3)은 모두 문서-코드 간 하이퍼파라미터 기본값 불일치로, **실제 학습 실행에는 영향을 주지 않는다**(train.py의 main()이 모든 값을 명시적으로 설정하므로). 그러나 코드의 신뢰성과 유지보수성을 위해 통일하는 것을 권고한다.

과학적 엄밀성 측면에서는 통계적 유의성 검증(복수 시드 실험)이 부재하여 논문 수준의 결과 보고에는 보완이 필요하다. 그러나 초기 실험 및 개념 검증(proof-of-concept) 단계로서는 충분한 품질을 갖추고 있다.

---

## 후속 실험 제안

1. **복수 시드 실험**: seed=42, 43, 44로 3회 반복 실행하여 결과의 안정성 확인
2. **Ablation Study**: 각 physics loss를 하나씩 제거하며 기여도 분석 (evaluate.py에서 쉽게 수행 가능)
3. **시퀀스 모델 비교**: 현재 단일 스텝 MLP 대비 LSTM/Transformer의 궤적 복원 성능 비교
4. **다중 궤적 일반화**: 학습에 사용하지 않은 별도 주행 데이터로 일반화 성능 평가
5. **Physics loss 가중치 튜닝**: Optuna를 활용한 체계적 하이퍼파라미터 탐색 (TrainingConfig 기반으로 통합 용이)
