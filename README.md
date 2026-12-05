# Humanoid v10 · SuperMimic F26 정책 가중치

Humanoid v10(26 모터, F26 인터페이스)용 SuperMimic 정책 중 가장 잘 동작하는 두 개.
추론에 필요한 actor만 담았다. 학습 재개용 전체 체크포인트(critic, world model,
optimizer 포함, 146–157 MB)는 원본 작업 폴더 `supermimic-v10/runs/`에 남아 있다.

| 폴더 | 용도 | 원본 | 결과 (MuJoCo) |
|---|---|---|---|
| `motion-tracking_arm-mapping-10k/` | 참조 모션 추종 | `20261129-195629-arm-mapping-all-warm10k/checkpoint-10000.pt` (BONES 30k에서 10k 추가 학습, 24클립) | 평가 5/5 클립 완주, 관절 RMSE 0.12–0.15 rad, 어깨 yaw RMSE 3–19° (수정 전 74–112°) |
| `velocity_hold-100k/` | 속도 명령 (걷기·조깅·달리기) | `20261129-045855-hold-velocity-100k/checkpoint.pt` (100k iter) | 속도 MAE 1.27 → 0.13 m/s, 최대 명령 3.80 m/s |

각 폴더:

- `policy.onnx` — 추론용 그래프 (opset 18, 배치 1 고정)
- `actor.pt` — PyTorch actor state_dict (`MultiEncoderAE`)
- `job.json` — 학습 설정과 원본 체크포인트 정보
- `test_vectors.npz` — 무작위 입력 64개와 PyTorch 출력. 런타임 검증용

## 그래프

```
obs[1,93] ───────────────────────────────────────────────┐
goal ─ goal 정규화 ─ encoder(→32) ─ tanh ─────────────────┴ concat(125) ─ decoder ─ clamp(±100) ─ actions[1,26]
```

- 모든 MLP는 `Linear → LayerNorm → GELU`, 은닉층 2048-1024-512-256.
- obs 정규화는 없다(항등). goal 정규화(평균·표준편차)는 그래프 안에 들어 있다.
- 모션 추종: 입력 `obs`, `goal`(580). 속도: 입력 `obs`, `command`(3).

## 입력 obs (93, 50 Hz, 1프레임)

`f26.py`의 `format_actor` / `read_mujoco_actor`가 기준이다. 순서는 `MOTORS` 순서(MuJoCo 관절 순서와 다름).

| 구간 | 개수 | 내용 | clip → scale |
|---|---|---|---|
| 0–25 | 26 | 모터 위치 (tendon 길이, rad) | ±10 → ×1 |
| 26–51 | 26 | 모터 속도 | ±200 → ×0.05 |
| 52–57 | 6 | 자이로 (lower_imu, upper_imu) | ±100 → ×0.25 |
| 58–63 | 6 | 중력 방향 (두 IMU) | ±10 → ×1 |
| 64–89 | 26 | 직전 action (raw) | ±100 → ×1 |
| 90–92 | 3 | 속도 명령 (vx, vy, yaw rate) | × (2, 2, 0.25) |

- 속도 정책: `command`에도 같은 3개 값(스케일 전 m/s, m/s, rad/s)을 넣는다. 학습 최대 속도 3.80 m/s.
- 모션 추종: obs 90–92에는 참조 골반의 전진 속도, 0, yaw rate(±1.5 rad/s clip)를 넣는다.
  `goal`(580)은 SuperMimic 공식 motion goal 항(참조 모션 윈도우)이다. 같은 값을 만들려면
  SuperMimic `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`와 mjlab_research
  `379c55e88b1dec73f93943e524a879b2ebbf45c5`의 관측 구성을 따라야 한다.

## 출력 actions (26)

`MOTORS` 순서의 raw 값. **모터 위치 목표 = action × 0.25** (offset 0). 커플링된 세 쌍
(발목 2쌍, 허리 pitch/roll)은 모터 축 기준이라 관절 각으로 바꿀 때 `f26.py`의 `COUPLED`를 쓴다.
시뮬레이션 기준 PD 게인과 토크 한계는 `f26.py`의 `PD`.

## 검증

```bash
pip install onnxruntime numpy
python verify_onnx.py motion-tracking_arm-mapping-10k velocity_hold-100k
```

두 정책 모두 PyTorch와의 최대 차이 6e-6 이하. CPU 1회 추론 약 0.9 ms.

## 다시 만들기

SuperMimic 런타임에서 실행한다.

```bash
python export_onnx.py <checkpoint.pt> motion   motion-tracking_arm-mapping-10k
python export_onnx.py <checkpoint.pt> velocity velocity_hold-100k
```

## 주의

- 검증한 것은 "같은 입력이면 PyTorch와 같은 출력"까지다. 실기 obs 구성, 모터 방향·오프셋은 따로 맞춰야 한다.
- 로봇 모델 해시: `job.json`의 `robot_sha256` (v10 `v10.xml`). 다른 모델에는 맞지 않는다.
