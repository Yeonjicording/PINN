# 00. 사용자 입력 정리

## 문제 정의
- **유형**: 회귀 (Regression) — 시계열 센서 데이터 기반 위치/자세 변화량 예측
- **접근법**: PINN (Physics-Informed Neural Network)
- **목적**: GPS 불가 환경에서 IMU 센서만으로 자율이동로봇의 위치 및 자세 추정

## 데이터

### 입력 1: IMU_raw (CSV)
| 열 | 설명 | 단위 |
|----|------|------|
| t | 타임스탬프 | s |
| dt | 스텝 간 시간차 | s |
| wx | X축 각속도 | rad/s |
| wy | Y축 각속도 | rad/s |
| wz | Z축 각속도 | rad/s |
| ax | X축 직선가속도 | m/s² |
| ay | Y축 직선가속도 | m/s² |
| az | Z축 직선가속도 | m/s² |

### 입력 2: Odom — Ground Truth (CSV, LIO-SAM 기반)
| 열 | 설명 | 단위 |
|----|------|------|
| t | 타임스탬프 | s |
| x | X축 위치 | m |
| y | Y축 위치 | m |
| z | Z축 위치 | m |
| qx | 쿼터니언 X | - |
| qy | 쿼터니언 Y | - |
| qz | 쿼터니언 Z | - |
| qw | 쿼터니언 W | - |

### 전처리 요구사항
- Odom 절대값 → 상대값 변환: dx, dy, dz, d(qx, qy, qz, qw)
- 두 데이터 간 타임스탬프 동기화 (보간)
- MLP 입력에 절대값 직접 입력 금지

## 모델 구조

### 입력 (MLP Input)
- IMU 데이터: wx, wy, wz, ax, ay, az (6차원)
- dt: 시간 간격 (1차원)
- 총 7차원 입력

### 출력 (MLP Output)
- 예측 상대 위치/자세: dx', dy', dz', dqx', dqy', dqz', dqw' (7차원)

## Physics Loss 조건

### 1. 정지 상태 감지 (Zero Velocity Update, ZUPT)
- 로봇 정지 시 알고리즘 비활성화
- 정지 판별: 각속도 및 가속도 크기가 임계값 이하

### 2. Non-Holonomic 제약 (Agile Scout 플랫폼)
- 4륜 스키드 스티어링 로봇
- 측면 미끄러짐 제한 (lateral velocity ≈ 0)
- 수직 방향 속도 제한 (z-velocity ≈ 0, 평면 이동)

### 3. 크기 규제 (Magnitude Regularization)
- 예측 변화량이 비정상적으로 큰 값 방지
- 물리적으로 가능한 범위 내 제한

### 4. 자이로 신뢰도 우선 (Gyroscope Trust Priority)
- 각속도 데이터가 직선가속도보다 상대적으로 더 신뢰할 만함
- 자세(orientation) 관련 loss에 더 높은 가중치 부여

## 제약 조건
- **실행 환경**: Google Colab (GPU 활용)
- **프레임워크**: PyTorch
- **로봇 플랫폼**: Agile Robotics Scout (non-holonomic, 4WD skid-steer)
- **데이터 형식**: CSV 파일 업로드 방식
- **추론 시 odometry 없음**: IMU only surrogate model

## 목표 메트릭
- 위치 추정 오차 (Position RMSE): 최소화
- 자세 추정 오차 (Orientation Error): 최소화
- Physics constraint 위반률: 0에 근접
- 누적 드리프트 억제 효과 검증
