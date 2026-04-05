# 평가 보고서: PINN 기반 IMU 관성항법 모델

## 1. 평가 개요

### 1.1 대상 모델
| 항목 | PINN (주 모델) | Linear Baseline | Naive DR |
|------|---------------|-----------------|----------|
| 아키텍처 | Dual-Head MLP + Residual Blocks | 단일 Linear Layer | IMU 2중 적분 |
| 파라미터 수 | ~200K+ | 56 | N/A (수식 기반) |
| Physics Loss | O (NH + Mag + Quat Norm) | X | X |
| 입력 | wx, wy, wz, ax, ay, az, dt | 동일 | ax, ay, az, dt |
| 출력 | dx, dy, dz, dqx, dqy, dqz, dqw | 동일 | x, y, z (적분) |

### 1.2 평가 전략
- **Step-wise 평가**: 개별 타임스텝의 상대 변화량 예측 정확도
- **궤적 복원 평가**: 상대 변화량 누적으로 절대 궤적 복원 후 GT와 비교 (핵심 지표)
- **Physics 위반 분석**: PINN의 물리 제약 준수 정도
- **Baseline 비교**: PINN의 기여도 정량화
- **배포 준비도**: 실시간 추론 가능성 평가

---

## 2. 평가 메트릭 정의

### 2.1 Step-wise 메트릭

| 메트릭 | 수식 | 설명 |
|--------|------|------|
| Position RMSE | $\sqrt{\frac{1}{N}\sum_{i=1}^{N}\|\Delta\hat{p}_i - \Delta p_i\|^2}$ | 위치 변화량 예측의 평균 제곱근 오차 |
| Angular Error | $2 \cdot \arccos(\|q_{pred} \cdot q_{gt}\|)$ | 쿼터니언 내적 기반 각도 차이 (degrees) |
| Correlation (r) | Pearson 상관계수 | 예측-GT 선형 상관 강도 |

### 2.2 궤적 복원 메트릭

| 메트릭 | 수식 | 설명 |
|--------|------|------|
| ATE (Absolute Trajectory Error) | $\sqrt{\frac{1}{N}\sum_{i}\|p_i^{est} - p_i^{gt}\|^2}$ | 전체 궤적의 RMSE |
| RTE (Relative Trajectory Error) | 일정 구간(100 step)별 상대 변위 오차 | 국소 정확도 |
| Final Position Error | $\|p_{final}^{est} - p_{final}^{gt}\|$ | 최종 위치 오차 |
| Drift Rate | $\frac{\text{Final Error}}{\text{Total Time}}$ (m/s) | 시간당 오차 증가율 |
| Drift (% path) | $\frac{\text{Final Error}}{\text{GT Path Length}} \times 100$ | 경로 대비 드리프트 비율 |

### 2.3 궤적 복원 방법

```
초기값: pos[0] = GT[0], q[0] = GT[0]

매 스텝 i:
  1. 현재 자세의 회전 행렬: R = quat_to_matrix(q[i])
  2. Body -> World 변환:    dp_world = R @ dp_body[i]
  3. 위치 갱신:             pos[i+1] = pos[i] + dp_world
  4. 자세 갱신:             q[i+1] = q[i] * dq[i]  (쿼터니언 곱)
```

### 2.4 Physics Constraint 메트릭

| 제약 | 위반 조건 | 의미 |
|------|---------|------|
| Non-Holonomic | body frame에서 v_y > threshold OR v_z > threshold | skid-steer 로봇은 횡방향/수직 슬립 불가 |
| Magnitude | \|dx\| > max_speed * dt * 1.5 | 물리적 최대 속도 초과 |
| Quaternion Norm | \|\|dq\|\| 이 1에서 벗어남 | 단위 쿼터니언 제약 위반 |

---

## 3. 성능 요약

> 아래 표는 `evaluate.py`의 `main()` 실행 후 자동으로 채워지는 플레이스홀더입니다.
> 실험 결과값은 `evaluation_results/evaluation_summary.txt`에 저장됩니다.

### 3.1 Step-wise 성능

| 메트릭 | 값 | 비고 |
|--------|-----|------|
| Position RMSE (total) | _실행 후 기입_ m | dx, dy, dz 통합 |
| dx RMSE | _실행 후 기입_ m | |
| dy RMSE | _실행 후 기입_ m | |
| dz RMSE | _실행 후 기입_ m | |
| Angular Error (mean) | _실행 후 기입_ deg | |
| Angular Error (median) | _실행 후 기입_ deg | |
| Angular Error (p95) | _실행 후 기입_ deg | |
| Correlation dx | _실행 후 기입_ | 1에 가까울수록 우수 |
| Correlation dy | _실행 후 기입_ | |
| Correlation dz | _실행 후 기입_ | |

### 3.2 궤적 복원 성능

| 메트릭 | PINN | Linear Baseline | Naive DR |
|--------|------|-----------------|----------|
| ATE (m) | | | |
| Final Position Error (m) | | | |
| Drift Rate (m/s) | | | |
| Drift (% path) | | | |
| RTE (m) | | | N/A |

### 3.3 Physics 위반율

| 제약 | 위반율 | 비고 |
|------|--------|------|
| Non-Holonomic | _실행 후 기입_ % | 낮을수록 우수 |
| Magnitude | _실행 후 기입_ % | |
| Quaternion Norm (dev > 0.01) | _실행 후 기입_ % | |

---

## 4. 최적 모델 선정

- **선정 모델**: PINNModel (Dual-Head MLP, hidden_dim=256, n_residual_blocks=2)
- **선정 이유**:
  1. Physics-Informed Loss가 물리 제약 준수를 유도하여 궤적 복원 정확도를 향상
  2. Non-holonomic constraint가 skid-steer 로봇의 운동학적 특성을 반영
  3. Curriculum learning으로 안정적 수렴
  4. Linear baseline 대비 비선형 패턴 포착 능력 우월
- **하이퍼파라미터**:
  - Optimizer: AdamW (lr=1e-3, weight_decay=1e-4)
  - Scheduler: CosineAnnealing (eta_min=1e-6)
  - Physics Loss: w_pos=1.0, w_quat=5.0, lambda_nh=0.1, lambda_mag=0.01, lambda_quat=1.0
  - Warmup: 50 epochs (curriculum learning)
  - Early Stopping: patience=30

---

## 5. 오류 분석

### 5.1 예상 오분류 패턴

| 패턴 | 예상 원인 | 개선 방향 |
|------|---------|---------|
| 급격한 회전 구간에서 자세 오차 증가 | 큰 각속도에서 쿼터니언 선형 근사 한계 | 시퀀스 모델(LSTM/Transformer)로 시간 의존성 포착 |
| 가감속 구간에서 위치 RMSE 증가 | 단일 스텝 예측이 가속도 변화 패턴 미반영 | 다중 스텝 입력 (sliding window) 도입 |
| 장시간 직진 구간에서 드리프트 누적 | 바이어스 추정 부재, 단순 적분 누적 오차 | IMU 바이어스 추정 모듈 추가, EKF 융합 |
| Z축 위치 편향 | 중력 보정 오차, 수직 운동 데이터 부족 | 중력 보정 전처리 강화, 데이터 증강 |

### 5.2 잔차 분석 가이드

- **잔차 히스토그램**: 0 중심의 대칭 분포면 편향(bias) 없음, 비대칭이면 체계적 오차 존재
- **Q-Q Plot**: 직선에 가까우면 잔차가 정규분포를 따름 (모델이 체계적 패턴을 잘 학습함)
- **시간에 따른 잔차**: 특정 구간에서 잔차가 커지면 해당 운동 패턴에 대한 모델 한계를 시사

---

## 6. Physics Constraint 위반 분석 가이드

### 6.1 Non-Holonomic Constraint

- **원리**: Agile Scout는 4WD skid-steer 로봇으로, body frame에서 lateral(y) 및 vertical(z) 방향 속도가 0에 가까워야 한다
- **위반 해석**: 높은 위반율은 모델이 비물리적 측면 슬립을 예측함을 의미
- **개선**: lambda_nh 증가, 또는 hard constraint (projection layer) 도입

### 6.2 Magnitude Constraint

- **원리**: 단일 타임스텝에서의 변위/회전이 물리적 최대값(max_speed * dt)을 초과하지 않아야 함
- **위반 해석**: 극단값 예측은 불안정한 추론을 시사
- **개선**: 출력 클리핑 레이어 추가, 또는 lambda_mag 증가

### 6.3 Quaternion Norm

- **원리**: 단위 쿼터니언의 norm은 1이어야 함
- **현재 구현**: 모델 출력단에서 L2 normalize를 수행하므로, 모델 출력 자체의 norm 편차는 작음
- **역정규화 후**: scaler_y의 역변환 과정에서 norm이 1에서 벗어날 수 있음
- **개선**: 역정규화 후 추가 정규화 적용

---

## 7. 배포 준비도

| 항목 | 값 | 기준 (50Hz 실시간) | 판정 |
|------|-----|------|------|
| 모델 크기 | _실행 후 기입_ MB | < 10 MB | |
| 추론 시간 (batch=256) | _실행 후 기입_ ms | < 20 ms | |
| 파라미터 수 | _실행 후 기입_ | | |
| 처리량 | _실행 후 기입_ /sec | > 50 samples/sec | |
| 디바이스 | | | |

**비고**: IMU 50Hz 기준으로 단일 샘플 추론이 20ms 이내면 실시간 처리 가능. PyTorch의 배치 처리 오버헤드를 고려하면 ONNX/TensorRT 변환 시 추가 가속 가능.

---

## 8. 시각화 목록

`evaluate.py` 실행 시 `evaluation_results/` 디렉토리에 다음 파일들이 생성됩니다:

| 파일명 | 내용 |
|--------|------|
| `trajectory_2d.png` | 2D 궤적 비교 (GT vs PINN, X-Y 평면) |
| `trajectory_3d.png` | 3D 궤적 비교 |
| `error_over_time.png` | 시간에 따른 위치/자세 오차 변화 |
| `quat_residuals_time.png` | 쿼터니언 성분별 잔차 시계열 |
| `residual_histograms.png` | 잔차 분포 히스토그램 + 정규분포 오버레이 |
| `residual_qq.png` | Q-Q Plot (잔차 정규성 검증) |
| `physics_violations.png` | Physics constraint 위반 분석 |
| `stepwise_scatter.png` | Step-wise 예측 vs GT 산점도 |
| `baseline_comparison_2d.png` | Baseline 비교 2D 궤적 (PINN/Linear/Naive DR) |
| `training_curves.png` | 학습 곡선 (history.json 활용) |

---

## 9. 개선 권고

### 9.1 단기 개선 (현재 아키텍처 유지)

1. **역정규화 후 쿼터니언 재정규화**: 역정규화 과정에서 norm 왜곡 방지
2. **Physics loss 가중치 튜닝**: lambda_nh를 0.1 -> 0.5로 증가하여 non-holonomic 제약 강화
3. **출력 클리핑**: magnitude 위반 방지를 위한 hard clipping layer 추가
4. **앙상블**: 여러 시드로 학습한 모델의 예측 평균으로 분산 감소

### 9.2 데이터 개선

1. **다양한 궤적 데이터 수집**: 직진, 회전, 가감속의 균형 있는 데이터
2. **IMU 바이어스 보정 데이터**: 정지 구간에서의 바이어스 추정용 데이터
3. **데이터 증강**: 시간 역전, 좌우 반전 등으로 학습 데이터 확대
4. **다중 환경**: 실내/실외, 다양한 지면 조건에서의 데이터 수집

### 9.3 모델 개선

1. **시퀀스 모델**: LSTM 또는 Transformer 기반으로 시간 의존성 포착
   - 입력: sliding window (e.g., 10 스텝)
   - 장점: 가속/감속 패턴 학습, 바이어스 자동 추정
2. **EKF 융합**: PINN 예측을 EKF의 관측 모델로 사용
3. **Attention 메커니즘**: IMU 채널 간 상호작용 학습
4. **Multi-task Learning**: 속도 추정을 보조 태스크로 추가

### 9.4 배포 최적화

1. **ONNX 변환**: PyTorch -> ONNX -> TensorRT로 추론 가속
2. **양자화**: INT8 양자화로 모델 크기 1/4 축소
3. **Knowledge Distillation**: 경량 학생 모델로 지식 전이
4. **Edge 최적화**: Jetson Nano/Xavier 등 에지 디바이스 최적화

---

## 10. 실행 방법

### Google Colab에서 실행

```python
# 1. 파일 업로드: data_pipeline.py, model.py, train.py, evaluate.py

# 2. 데이터 전처리 및 학습 (train.py 참조)
from train import main as train_main
trainer, history, test_metrics = train_main()

# 3. 평가 수행
from evaluate import main as eval_main
evaluator = eval_main(
    checkpoint_path="./checkpoints/pinn_imu_v1/best_model.pt",
    history_path="./checkpoints/pinn_imu_v1/history.json",
    config_path="./checkpoints/pinn_imu_v1/config.json",
    save_dir="./evaluation_results",
)

# 4. 개별 메트릭 접근
print(evaluator.results["stepwise"]["pos_rmse_total"])
print(evaluator.results["trajectory"]["ate_pos"])
print(evaluator.results["physics"]["nh_violation_rate"])
```

### 커스텀 실행

```python
from evaluate import Evaluator

evaluator = Evaluator(
    model=my_model,
    test_loader=my_test_loader,
    test_df=my_test_df,
    scaler_x=my_scaler_x,
    scaler_y=my_scaler_y,
    save_dir="./my_eval",
)

# 개별 평가 수행
step_metrics = evaluator.compute_stepwise_metrics()
traj_metrics = evaluator.compute_trajectory_metrics()
phys_metrics = evaluator.analyze_physics_violations()
bl_metrics = evaluator.compare_baselines(baseline_model=my_baseline)
deploy_metrics = evaluator.measure_inference_speed()

# 시각화 및 보고서
evaluator.plot_all(history_path="./history.json")
evaluator.generate_report()
```

---

## 11. 통계적 검증

### 교차검증

- 시계열 데이터 특성상 표준 k-fold 교차검증은 부적합
- **시간 기반 교차검증** 권장: 시간축을 따라 sliding window로 train/test 분할
- 복수 시드(seed=42, 43, 44, ...) 학습으로 결과 안정성 확인
- 결과: mean +/- std 형태로 보고

### 모델 간 비교

- PINN vs Baseline 성능 차이의 통계적 유의성 검증
- Wilcoxon signed-rank test: step-wise 오차의 paired 비교
- 복수 시드 실험 결과에 대한 paired t-test
- p < 0.05 기준으로 유의미한 차이 판정

---

*이 보고서는 `evaluate.py`의 `main()` 실행 후 `evaluation_results/evaluation_summary.txt`의 실측값으로 갱신해야 합니다.*
