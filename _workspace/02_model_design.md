# 모델 아키텍처 설계

## 문제 정의

| 항목 | 값 |
|------|-----|
| 문제 유형 | 회귀 (Physics-Informed Neural Network) |
| 입력 형상 | (batch_size, 7) -- [wx, wy, wz, ax, ay, az, dt] |
| 출력 형상 | (batch_size, 7) -- [dx, dy, dz, dqx, dqy, dqz, dqw] |
| 평가 메트릭 | Position RMSE (m), Orientation Angular Error (deg), Physics Violation Rate |
| 프레임워크 | PyTorch |
| 실행 환경 | Google Colab (T4/V100 GPU) |

---

## 아키텍처 다이어그램

```
 Input (7)                          
 [wx, wy, wz, ax, ay, az, dt]      
         |                          
    +---------+                     
    | Linear  | 7 -> 256            
    | LayerNorm|                    
    | SiLU    |                     
    | Dropout |                     
    +---------+                     
         |                          
    +---------+                     
    | Linear  | 256 -> 256          
    | LayerNorm|                    
    | SiLU    |                     
    | Dropout |                     
    +---------+                     
         |                          
    +----+----+                     
    | Residual | 256 -> 256 -> 256  
    | Block    | (Linear-LN-SiLU-  
    |          |  Linear + skip)    
    +----+----+                     
         |                          
    +----+----+                     
    | Residual | 256 -> 256 -> 256  
    | Block    |                    
    +----+----+                     
         |                          
    +----+-------+                  
    |            |                  
+-------+  +--------+              
| Pos   |  | Quat   |              
| Head  |  | Head   |              
| 256   |  | 256    |              
| ->128 |  | ->128  |              
| ->3   |  | ->4    |              
+-------+  +--------+              
    |            |                  
    |       [Normalize]             
    |            |                  
    +----+-------+                  
         |                          
 Output (7)                         
 [dx, dy, dz, dqx, dqy, dqz, dqw] 
```

### 설계 결정 근거

1. **Dual-Head 구조**: 위치(3D)와 자세(4D quaternion)는 물리적 성질이 다르다. 위치는 유클리드 공간, 자세는 SO(3) 회전군 위의 단위 쿼터니언이므로 출력 헤드를 분리하여 각각의 특성에 맞는 처리가 가능하다.

2. **Residual Connection**: 입력-출력 간 매핑이 근소한 변화량(identity에 가까운 변환)이므로 residual learning이 유리하다. 특히 dt가 작은 경우 변화량도 작아 residual 구조가 학습을 안정화한다.

3. **SiLU (Swish) 활성화**: ReLU 대비 smooth한 gradient를 제공하여 physics loss의 gradient flow에 유리하다. PINN에서는 2차 미분까지 활용할 수 있는 smooth 활성화가 권장된다.

4. **LayerNorm**: BatchNorm 대비 배치 크기에 독립적이며, 추론 시 단일 샘플 처리에 안정적이다.

5. **쿼터니언 출력 정규화**: 쿼터니언 헤드 출력에 L2 정규화를 적용하여 단위 쿼터니언 제약을 구조적으로 보장한다.

6. **256 히든 유닛**: 입력 7차원, 출력 7차원의 비교적 저차원 문제이므로 과도한 파라미터를 피하면서도 비선형 매핑을 충분히 표현할 수 있는 크기이다.

---

## 모델 후보

### 베이스라인: Linear Regression
- 구조: `Linear(7, 7)` -- 단일 선형 변환
- 파라미터 수: 7 * 7 + 7 = 56
- 선정 이유: 최소 복잡도 베이스라인. IMU 측정값과 변화량 간의 선형 관계 정도를 측정하여, 신경망의 비선형 모델링 기여도를 정량화한다.

### 후보 1: PINN-MLP (주력 모델)
- 구조: 위 아키텍처 다이어그램 참조
  - Shared backbone: 2 FC layers + 2 Residual blocks (256 units)
  - Position head: 256 -> 128 -> 3
  - Quaternion head: 256 -> 128 -> 4 (+ L2 normalize)
- 파라미터 수: 약 270K
  - Backbone: (7*256+256) + (256*256+256) + 2*(256*256+256+256*256+256) = ~396K
  - Pos head: 256*128+128 + 128*3+3 = ~33K
  - Quat head: 256*128+128 + 128*4+4 = ~33K
  - 총계: ~266K
- 선정 이유: Physics-informed loss와 결합하여 물리 법칙 준수를 강제. Dual-head 구조로 위치/자세 독립 최적화.
- Transfer Learning: 없음 (도메인 특화 태스크)

### 후보 2: PINN-MLP-Light (경량 모델)
- 구조: 후보 1과 동일 구조, 히든 유닛 128로 축소
  - Shared backbone: 2 FC layers + 1 Residual block (128 units)
  - Position head: 128 -> 64 -> 3
  - Quaternion head: 128 -> 64 -> 4
- 파라미터 수: 약 55K
- 선정 이유: 데이터 볼륨이 적을 경우(~1만 샘플 이하) 과적합 방지. 빠른 학습/추론으로 실시간 IMU 처리 가능성 탐색.

---

## Physics-Informed Loss Functions

### 총 Loss 공식

```
L_total = L_data + lambda_nh * L_nh + lambda_mag * L_mag + lambda_quat * L_quat
```

여기서 `L_data`는 이미 gyroscope trust priority를 반영한 가중 데이터 손실이다.

### (a) Data Loss -- Gyroscope Trust Priority 통합

```
L_data = w_pos * MSE(pos_pred, pos_gt) + w_quat * MSE(quat_pred, quat_gt)
```

- `w_pos = 1.0`, `w_quat = 5.0` (기본값)
- **물리적 근거**: IMU 자이로스코프의 각속도 적분은 가속도계의 이중 적분보다 드리프트가 적다. 따라서 자세(쿼터니언) 예측이 더 신뢰성 있는 학습 신호를 제공하므로 가중치를 높인다.

### (b) Non-Holonomic Constraint Loss

```
v_body = R(q)^T * [dx, dy, dz]^T / dt
L_nh = mean(v_body_y^2 + v_body_z^2)
```

- **물리적 근거**: Agile Scout는 4WD skid-steer 로봇으로, body frame 기준 측면(y) 및 수직(z) 방향 순간 속도가 0에 가깝다. 완전한 non-holonomic은 아니지만(skid-steer는 미끄러짐이 있음), soft constraint로 적용하여 비현실적 측면/수직 이동을 억제한다.
- **쿼터니언 -> 회전행렬 변환**: Hamilton convention (qx, qy, qz, qw)로 3x3 회전 행렬을 구성하여 world frame 변위를 body frame으로 변환한다.

### (c) Magnitude Regularization Loss

```
max_displacement = max_speed * dt_max = 1.5 * 0.02 = 0.03 m
max_dq_component = sin(max_omega * dt_max / 2) ≈ sin(1.0 * 0.02 / 2) ≈ 0.01

L_mag = mean(ReLU(|dx| - max_dx)^2 + ReLU(|dy| - max_dy)^2 + ReLU(|dz| - max_dz)^2
             + ReLU(|dqx| - max_dq)^2 + ReLU(|dqy| - max_dq)^2 + ReLU(|dqz| - max_dq)^2)
```

- **물리적 근거**: Scout 로봇의 최대 속도 ~1.5 m/s, 최대 각속도 ~1.0 rad/s를 기반으로 단일 타임스텝에서 물리적으로 가능한 최대 변화량을 계산한다. 이를 초과하는 예측에 quadratic penalty를 부과한다.
- **주의**: 이 값들은 역정규화 후의 실제 단위 기준이다. 정규화된 공간에서 적용하려면 scaler를 통해 변환해야 한다.

### (d) Quaternion Unit Norm Constraint

```
L_quat = mean((||dq||^2 - 1)^2)
```

- **물리적 근거**: 회전을 나타내는 쿼터니언은 반드시 단위 쿼터니언이어야 한다 (||q|| = 1). 모델 아키텍처에서 이미 L2 정규화를 적용하지만, loss에도 추가하여 이중 안전장치를 제공한다.
- **참고**: 네트워크 출력단에서 구조적으로 normalize를 수행하므로, 이 loss는 주로 학습 초기 안정화에 기여하며, 학습이 진행되면 자연스럽게 0에 수렴한다.

---

## 하이퍼파라미터 탐색 공간

| 파라미터 | 범위 | 분포 | 기본값 | 비고 |
|---------|------|------|--------|------|
| learning_rate | [1e-5, 1e-2] | log-uniform | 1e-3 | AdamW optimizer |
| batch_size | [256, 512, 1024] | categorical | 512 | 데이터 볼륨에 따라 조정 |
| hidden_dim | [128, 256, 512] | categorical | 256 | backbone 히든 유닛 |
| n_residual_blocks | [1, 2, 3] | categorical | 2 | residual block 수 |
| dropout | [0.0, 0.3] | uniform | 0.1 | 모든 드롭아웃 레이어 |
| weight_decay | [1e-6, 1e-3] | log-uniform | 1e-4 | AdamW L2 정규화 |
| w_pos | [0.5, 2.0] | uniform | 1.0 | 위치 loss 가중치 |
| w_quat | [2.0, 10.0] | uniform | 5.0 | 자세 loss 가중치 |
| lambda_nh | [0.01, 1.0] | log-uniform | 0.1 | non-holonomic loss |
| lambda_mag | [0.001, 0.1] | log-uniform | 0.01 | magnitude loss |
| lambda_quat | [0.01, 1.0] | log-uniform | 0.1 | quaternion norm loss |

---

## 손실 함수

- **선정**: Custom `PhysicsLoss` (MSE 기반 + Physics Penalties)
- **이유**: 표준 MSE만으로는 물리 법칙 위반을 방지할 수 없다. PINN 접근법의 핵심은 데이터 기반 loss와 물리 기반 loss의 결합이다.
- **클래스 가중치**: 해당 없음 (회귀 문제). 대신 위치/자세 간 loss 가중치로 밸런싱.

---

## 정규화 전략

| 기법 | 적용 위치 | 파라미터 | 비고 |
|------|---------|---------|------|
| Dropout | FC layers, Residual blocks 내부 | p=0.1 | 과적합 방지 |
| Weight Decay | AdamW optimizer | 1e-4 | L2 정규화 |
| Early Stopping | Training loop | patience=15 | val loss 기준 |
| LayerNorm | 각 FC layer 후 | - | 학습 안정화 |
| Gradient Clipping | Training loop | max_norm=1.0 | Physics loss gradient 폭발 방지 |
| Physics Loss | Loss function | lambda 스케줄링 | 물리 법칙 자체가 정규화 역할 |

### Physics Loss 가중치 스케줄링 (Curriculum Learning)

```
lambda(epoch) = lambda_final * min(1.0, epoch / warmup_epochs)
```

- `warmup_epochs = 20` (기본값)
- 학습 초기에는 데이터 loss에 집중하여 대략적인 매핑을 학습한 후, 점진적으로 physics constraint를 강화한다.
- 이유: 초기부터 physics loss가 강하면 gradient 충돌로 학습이 불안정해질 수 있다.

---

## 모델 구현 코드

`_workspace/experiment_code/model.py` 참조

### 코드 구성
1. **쿼터니언 유틸리티**: `quat_to_rotation_matrix()`, `quat_normalize()`
2. **ResidualBlock**: skip connection이 있는 FC block
3. **PINNModel**: Dual-head MLP (위치 + 자세)
4. **PhysicsLoss**: 4가지 physics loss 통합 클래스
5. **PhysicsLossScheduler**: curriculum learning 가중치 스케줄링
6. **BaselineModel**: 선형 회귀 베이스라인

---

## 학습관리자 전달 사항

| 항목 | 값 |
|------|-----|
| 모델 클래스 | `PINNModel(input_dim=7, hidden_dim=256, n_residual_blocks=2, dropout=0.1)` |
| 베이스라인 | `BaselineModel(input_dim=7, output_dim=7)` |
| 옵티마이저 | AdamW, lr=1e-3, weight_decay=1e-4 |
| 스케줄러 | CosineAnnealingWarmRestarts(T_0=50, T_mult=2) 또는 ReduceLROnPlateau |
| Loss | `PhysicsLoss(scaler_y, w_pos=1.0, w_quat=5.0, ...)` |
| Physics 스케줄링 | `PhysicsLossScheduler(warmup_epochs=20)` |
| Gradient Clipping | `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` |
| 에폭 수 | 최대 300, Early Stopping patience=15 |
| 체크포인트 | val_loss 기준 best model 저장 |
| 주의사항 | PhysicsLoss는 역정규화 후 실제 단위에서 계산됨. scaler_y 전달 필수 |

## 평가분석가 전달 사항

| 항목 | 값 |
|------|-----|
| 주요 메트릭 | Position RMSE (m), Orientation Angular Error (deg) |
| 보조 메트릭 | 각 Physics Loss 개별 값 (NH violation, Magnitude violation, Quat norm error) |
| 누적 평가 | 단일 스텝 오차를 누적하여 궤적 복원 후 ATE/RTE 계산 권장 |
| 역정규화 | `scaler_y.inverse_transform()` 적용 후 실제 단위로 평가할 것 |
| 베이스라인 비교 | LinearBaseline 대비 PINN의 개선율(%) 보고 |
| 모델 강점 | Physics constraint로 물리적으로 불가능한 예측 억제, non-holonomic 제약 반영 |
| 모델 약점 | 긴 궤적에서 누적 드리프트 불가피, skid-steer 미끄러짐 정확 모델링 어려움 |
| Ablation Study | 각 physics loss를 하나씩 제거하며 기여도 분석 권장 |
