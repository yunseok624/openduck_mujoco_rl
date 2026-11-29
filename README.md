# open_duck_rl

Open Duck Mini v2의 전방향 보행(전진·후진·옆걸음·회전) 정책을 순수 RL로 학습합니다(mjlab + RSL-RL PPO).

- 기본 학습 대상은 **omni** 단계입니다(`Mjlab-Velocity-Omni-OpenDuck`). 처음부터 네 방향을 한 번에 학습합니다.
- 이 문서는 **로컬 PC에 NVIDIA GPU가 있는 경우**를 기준으로 합니다. GPU가 없으면 [README_VASTAI.md](README_VASTAI.md)대로 vast.ai 인스턴스에서 학습합니다.
- mjlab `1.6.0` 고정 (올릴 때는 `pytest`부터 확인)

## 구조

```
src/open_duck_rl/
  robot/xmls/open_duck_mini_v2.xml   로봇 MJCF (수정하지 않음)
  robot/xmls/scene_flat_terrain.xml  floor + home 키프레임. sim2sim 전용
  robot/constants.py                 관절 순서, HOME, STS3215 액추에이터, 충돌 설정
  tasks/velocity_env_cfg.py          obs/action/명령/보상/종료/DR 전부 여기 (튜닝은 이 파일)
  tasks/mdp.py                       mjlab에 없는 보상·관측 항 (tracking, gait clock, 발 자세 ...)
  tasks/symmetry.py                  PPO 좌우 거울 증강 (관측·action 반전 규칙)
  tasks/__init__.py                  task 등록 + ONNX 메타데이터
  rl_cfg.py                          PPO 하이퍼파라미터 + symmetry_cfg
scripts/
  check_env.py        zero/random agent로 보상 항별 크기·부호 확인 (headless)
  sim2sim.py          ONNX를 일반 MuJoCo에서 실행. --compare-ckpt로 ONNX == PyTorch 확인
  analyze_policy.py   걸음·발 기울기·토크 포화·IMU 편향·yaw 편류 리포트
  record_sim2sim.py   전진/후진/좌/우/회전 시연 영상을 mp4로 녹화
tests/            실기 runtime 계약, 보상 항, omni 단계, 대칭, 커리큘럼 테스트
remote/           vast.ai 학습용 스크립트 (README_VASTAI.md). train.sh는 로컬 GPU에서도 동작
```

## 설치

필요한 것: NVIDIA GPU, **CUDA 13.0 이상을 지원하는 드라이버**(`uv.lock`의 torch가 CUDA 13 빌드), [uv](https://docs.astral.sh/uv/).

```bash
uv sync --group dev
uv run python -c "import torch; print(torch.cuda.is_available())"   # True여야 함
uv run pytest -q          # 첫 실행은 warp 커널 컴파일로 1분 정도
```
테스트와 `check_env.py`, `sim2sim.py`는 `CUDA_VISIBLE_DEVICES=""`(CPU)를 기본값으로 둡니다. 학습만 GPU를 씁니다.

## Task

| Task ID | 명령 범위 (vx, vy, wz) | 용도 |
|---|---|---|
| **`Mjlab-Velocity-Omni-OpenDuck`** | [-0.15, 0.15], [-0.15, 0.15], [-1.0, 1.0] | **기본.** 전진·후진·옆걸음·회전을 처음부터 한 번에 학습 |
| `Mjlab-Velocity-Flat-OpenDuck` | [0, 0.15], 0, 0 | 전진만 (forward 단계). 보상 실험·비교용 |
| `Mjlab-Stand-Flat-OpenDuck` | 모두 0 | 파이프라인 검증 (서 있기) |

단계별 명령 범위는 `velocity_env_cfg.py`의 `COMMAND_STAGES`에 있습니다.

## 1. 환경 확인

```bash
uv run python scripts/check_env.py --stage omni          # 보상 항별 크기·부호
uv run play Mjlab-Velocity-Omni-OpenDuck --agent zero    # viewer로 눈으로 확인
```
기대값: zero agent는 넘어지지 않고(`fell_over: 0`) 보상 항은 양수/작은 음수입니다. random agent는 자주 넘어지고 `action_rate_l2`가 크게 음수입니다.

## 2. 학습

```bash
bash remote/train.sh omni                         # 4096 env, 2500 iter, TensorBoard
OMNI_ITERS=4000 NUM_ENVS=2048 bash remote/train.sh omni
```
`train.sh`는 아래 명령을 감싼 것입니다. 직접 실행해도 됩니다.
```bash
MUJOCO_GL=egl uv run train Mjlab-Velocity-Omni-OpenDuck \
  --env.scene.num-envs 4096 --agent.max-iterations 2500 --video True --agent.logger tensorboard
```
- 결과는 `logs/rsl_rl/open_duck_omni/<run>/`에 저장됩니다(체크포인트 `model_*.pt`, `<run>.onnx`, `videos/train/`).
- GPU 메모리가 부족하면 `NUM_ENVS`를 줄입니다. 영상 녹화(EGL)가 안 되면 `VIDEO=False`로 둡니다.

### 로깅 (W&B 또는 TensorBoard)

`train.sh`는 시작할 때 `logger: W&B, project ..., entity ...` 또는 `logger: TensorBoard`를 출력합니다. 이 PC가 W&B에 로그인돼 있으면 W&B, 아니면 TensorBoard를 쓰고, `LOGGER=wandb`나 `LOGGER=tensorboard`로 직접 정할 수도 있습니다.

**W&B**: 계정마다 따로 씁니다. 학습하는 사람이 **자기 API 키**로 로그인하면 그 사람 계정에 기록됩니다. 키는 저장소에 들어가지 않습니다.
```bash
bash remote/wandb_login.sh      # 키 붙여넣기 (입력은 화면에 안 보임)
bash remote/train.sh omni       # 이제 W&B로 기록
```
- 키는 프롬프트에 표시되는 주소(`https://wandb.ai/authorize`)에서 복사합니다. 저장 전에 서버에서 키를 확인하고, 이 PC의 `~/.netrc`(권한 600)에만 저장합니다. 계정을 바꾸려면 다시 실행합니다. 프롬프트 없이 쓰려면 환경변수 `WANDB_API_KEY`를 설정합니다.
- 지표와 학습 영상, `model_*.pt`, `.onnx`가 학습 중에 계속 업로드됩니다. 다른 PC에서도 같은 계정으로 로그인하면 `uv run play Mjlab-Velocity-Omni-OpenDuck --wandb-run-path <entity>/open_duck_rl/<run_id>`로 파일을 받지 않고 바로 볼 수 있습니다(`<run_id>`는 run 페이지 Overview의 "Run path").
- 팀 계정이나 다른 프로젝트에 기록하려면: `WANDB_USERNAME=<팀 이름> WANDB_PROJECT=<프로젝트> bash remote/train.sh omni` (기본값은 키 주인의 계정, 프로젝트 `open_duck_rl`).
- wandb는 0.28.x로 고정했습니다. rsl-rl-lib 5.4.2가 wandb 0.29부터 없어진 설정(`start_method`)을 넘겨서, 0.29 이상에서는 W&B 로거로 학습을 시작하자마자 오류가 납니다.

**TensorBoard**: 계정 없이 로컬 `logs/rsl_rl/`에만 기록합니다.
```bash
uv run tensorboard --logdir logs/rsl_rl      # 브라우저에서 localhost:6006
```

명령 범위는 처음부터 고정입니다(vx ±0.15, vy ±0.15, wz ±1.0). 명령을 다시 뽑을 때마다 환경의 15%는 "직진 0, 제자리 회전만"(|wz| 0.1~1.0)을 받습니다. 균등 샘플링으로는 제자리 회전이 약 2%뿐이라 학습되지 않기 때문입니다.

**볼 지표**
- `Episode_Termination/fell_over` → 0
- `Train/mean_episode_length` → 약 430. 학습 중에는 에피소드를 평균 10초마다 무작위로 끝내므로(아래 "설계 결정"), 넘어지지 않아도 1000(20초)까지 가지 않습니다.
- `Episode_Reward/track_lin_vel_xy`, `track_ang_vel_z` ↑, `Metrics/twist/error_vel_xy`, `error_vel_yaw` ↓
- `Episode_Reward/leg_posture`, `foot_yaw_bias`, `feet_flat`: 걸음 모양
- 후진·옆걸음에서 발이 서로 부딪치면 `feet_distance`와 `foot_height`를 먼저 의심합니다.

**다른 단계**
```bash
bash remote/train.sh stand                                   # 명령 0, 300 iter
bash remote/train.sh forward                                 # 전진만, 2000 iter
RESUME=<run 폴더명> FORWARD_ITERS=1000 bash remote/train.sh forward   # 이어서 1000 iter 더
```
이어 학습할 때 `*_ITERS`는 총 iteration이 아니라 **추가로 돌릴** iteration 수입니다.

## 3. 확인 (sim2sim)

```bash
R=logs/rsl_rl/open_duck_omni/<run>
uv run python scripts/sim2sim.py $R/<run>.onnx --headless --cmd 0.1 0 0 --compare-ckpt $R/model_<N>.pt
uv run python scripts/sim2sim.py $R/<run>.onnx        # viewer: ↑↓ vx, ←→ vy, Q/E yaw, Space 정지, Backspace 리셋
uv run python scripts/analyze_policy.py $R/<run>.onnx  # 걸음·토크·IMU 편향·yaw 편류 리포트
MUJOCO_GL=egl uv run python scripts/record_sim2sim.py $R/<run>.onnx   # 전진/후진/좌/우/좌회전/우회전 mp4
uv run play Mjlab-Velocity-Omni-OpenDuck --checkpoint-file $R/model_<N>.pt   # mjlab viewer
```
`--compare-ckpt`의 `[compare] PASS`는 ONNX 안에 obs 정규화가 들어 있고 PyTorch 출력과 같다는 뜻입니다.

## 4. 보상 (omni)

최종 보상 = Σ(가중치 × 항) × step_dt(0.02 s). 값은 모두 `velocity_env_cfg.py`에 있고, 각 상수 옆 주석에 그 값을 정한 run과 측정 근거가 있습니다.

**과제**

| 항 | 가중치 | 하는 일 |
|---|---|---|
| `track_lin_vel_xy` | +2.5 | 명령 선속도(vx, vy)를 따라가면 보상. 0.4초 저역통과한 몸통 속도로 계산해서 걸음마다의 좌우 흔들림은 벌하지 않고, 평균 속도의 오차만 봅니다(Gaussian, std 0.07 m/s). |
| `track_ang_vel_z` | +2.0 | 명령 yaw 속도를 따라가면 보상(Gaussian, std 0.25 rad/s). |
| `alive` | +1.0 | 넘어지지 않고 살아 있는 매 step 보상. |

**몸통**

| 항 | 가중치 | 하는 일 |
|---|---|---|
| `upright` | +2.0 | 몸통이 수평일수록 보상(Gaussian, std² 0.05). 4° 기울면 step당 약 0.19 손해. |
| `lin_vel_z_l2` | −2.0 | 몸통 상하 속도² 벌점. 통통 튀는 걸음 억제. |
| `ang_vel_xy_l2` | −0.05 | 몸통 roll/pitch 각속도² 벌점. 흔들림 억제. |

**걸음 리듬과 발**

| 항 | 가중치 | 하는 일 |
|---|---|---|
| `feet_phase` | +0.5 | 발 접지 상태가 gait clock(주기 0.54 s, duty 0.58)과 맞는 발 개수만큼 보상. 좌우 발을 번갈아 딛게 합니다. 정지 명령이면 두 발 모두 접지가 정답. |
| `foot_height` | +1.5 | clock상 스윙 중인 발의 밑창 높이가 1.5 cm에 가까울수록 보상(Gaussian, std 1 cm). 발 끌기 방지. |
| `feet_air_time` | +0.5 | 발이 0.1~0.3초 동안 공중에 있으면 보상. 너무 짧은 종종걸음 방지. |
| `feet_distance` | −1.0 | 두 발의 좌우 간격이 150 mm보다 좁으면 부족분²에 비례해 벌점. 다리 꼬임·발 충돌 방지. |
| `feet_slip` | −0.1 | 접지 중인 발이 미끄러지는 속도² 벌점. |
| `feet_flat` | −10.0 | 접지 중인 발바닥의 기울기(sin²) 벌점. 발목에 roll 축이 없어서 밑창 roll = 몸통 roll + hip_roll이므로, 바깥 날로 서는 것과 몸통 기울기를 함께 겨냥합니다. 스윙 발은 공짜. |
| `foot_yaw_bias` | −3.0 | 접지 중인 발바닥의 몸통 기준 방향(toe 각도)을 1초 이동평균한 값에 L1 벌점. 걸음 중 방향 변화는 공짜이고, 계속 유지되는 팔자·안짱 각도만 벌합니다. |

**자세와 부드러움**

| 항 | 가중치 | 하는 일 |
|---|---|---|
| `leg_posture` | +1.0 | 다리 10개 관절이 HOME에 가까울수록 보상(관절별 Gaussian). 서 있을 때는 std가 좁고(HOME 유지), 걸을 때는 넓어서(hip_yaw 0.3, hip_roll 0.08, hip_pitch·knee 0.4, ankle 0.35 rad) 옆걸음의 hip_roll이나 회전의 hip_yaw를 과하게 벌하지 않습니다. |
| `joint_deviation_head` | −0.5 | 머리 4개 관절의 HOME 편차 L1 벌점. |
| `stand_still` | −0.2 | 정지 명령일 때 관절 편차와 관절 속도 벌점. 서 있을 때 꼼지락거리지 않게. |
| `action_rate_l2` | −0.1 → −1.0 | 연속한 action 차이² 벌점. 커리큘럼으로 iteration 500~1500에 걸쳐 −0.1에서 −1.0까지 올립니다. 처음부터 세면 "가만히 있기"가 최적이 돼 걸음을 못 배우기 때문입니다. |
| `joint_acc` | −1e−4 | 다리 10개 관절 가속도² 벌점. 빠르고 불규칙한 다리 동작 억제. |
| `torques_l2` | −0.001 | 관절 토크² 벌점. |
| `joint_pos_limits` | −10.0 | 관절이 소프트 한계(하드 한계의 95%)를 넘은 만큼 벌점. 무릎이 한계에 붙는 것 방지. |

`foot_x_bias`(앞뒤 발 엇갈림 벌점)는 구현돼 있지만 꺼져 있습니다(`OMNI_FOOT_X_BIAS = False`).

PPO는 매 미니배치의 좌우 거울 사본을 함께 학습합니다(`rl_cfg.py`의 `symmetry_cfg`, `tasks/symmetry.py`). 한쪽으로 기울거나 한 발만 다르게 쓰는 비대칭 걸음을 막습니다. mirror loss는 끄고 `Loss/symmetry`로 기록만 합니다.

## 5. 설계 결정

- **선속도 tracking**: mjlab 내장 항 대신 직접 구현했습니다. 내장 항은 z 속도와 roll/pitch 각속도까지 exp 안에서 벌해서, 오리 걸음의 자연스러운 흔들림을 강하게 벌합니다. omni에서는 저역통과 속도를 써서, 옆걸음 명령은 정확히 따르게 하면서 걸음마다의 흔들림은 허용합니다.
- **gait clock** (`USE_GAIT_PHASE = True`): 주기 0.54 s, duty 0.58(양발 지지 약 16%). actor obs 끝에 `gait_phase` 2개가 붙으므로 runtime도 같은 clock을 넣어야 합니다. 학습 중에는 episode마다 시작 위상을 무작위로 정해 한쪽 발이 항상 먼저 움직이지 않게 합니다. play/sim2sim/runtime은 위상 0에서 시작합니다.
- **발 높이 보상**: 미터 단위 벌점은 추종 보상의 0.1~0.2% 크기라 정책이 무시해서, 스윙 발 밑창 높이의 Gaussian 보상으로 바꿨습니다. 스윙 여부는 gait clock으로 정하므로, 스윙 구간에 발을 바닥에 두면 거의 0점입니다.
- **무작위 재시작** (`RANDOM_RESET_MEAN_S = 10`): 학습 중에만 매 스텝 작은 확률로 에피소드를 "시간 초과"로 끝냅니다(평균 10초). 정책이 서는 법을 배우면 모든 env가 같은 순간에 20초를 채우고 다 같이 재시작하게 되는데, 그 사이에는 학습 데이터에 "막 시작한 자세"가 없어서 정책이 시작 직후 자세를 바로잡는 법을 잊습니다. 시간 초과로 처리하므로 학습 목표는 같고, play/sim2sim에는 적용하지 않습니다. 0으로 두면 끕니다.
- **종료 조건**: 충돌 geom이 발바닥 두 개뿐이라 몸통이 바닥을 통과할 수 있습니다. 그래서 기울기 43°와 base 높이 0.08 m(HOME 0.16 m) 두 조건을 둡니다. `sim2sim.py`의 넘어짐 판정도 43°입니다.
- **DR**: 아직 꺼져 있습니다(`ENABLE_DR = False`). 걸음 모양을 먼저 맞추고 켭니다. `DR_*` 항목(마찰 0.5–1.0, 질량 ×0.9–1.1, 토르소 CoM ±5 cm, kp ×0.9–1.1, encoder bias ±0.03, action/IMU 지연 0–2 step, push)을 하나씩 켜며 재학습합니다. 백래시와 BAM 액추에이터 모델은 아직 없습니다.

## 6. 실기 runtime과의 계약 (`tests/test_obs_layout.py`)

- 제어 50 Hz. 목표 위치 = `HOME + 0.25 * action`. action 14개, 순서는 아래 관절 순서
- 관절 순서와 HOME: runtime `HWI.joints`, `init_pos`와 같음 (테스트로 고정)
  `left_hip_yaw, left_hip_roll, left_hip_pitch, left_knee, left_ankle, neck_pitch, head_pitch, head_yaw, head_roll, right_hip_yaw, ..., right_ankle`
- actor obs 53차원. 정규화는 ONNX 안에 있으므로 **raw 값**을 넣습니다.

| 순서 | 항 | 차원 | 실기에서 |
|---|---|---|---|
| 1 | `base_ang_vel` | 3 | IMU gyro (rad/s, IMU 프레임) |
| 2 | `projected_gravity` | 3 | 몸통 기준 중력 단위벡터. 똑바로 서면 (0, 0, -1) |
| 3 | `joint_pos` | 14 | 현재 위치 − HOME |
| 4 | `joint_vel` | 14 | 관절 속도 (rad/s, **스케일 없음**) |
| 5 | `actions` | 14 | 직전 정책 출력 (0.25 곱하기 전) |
| 6 | `command` | 3 | vx, vy, wz |
| 7 | `gait_phase` | 2 | sin, cos(2π·step·0.02/period), 정책 시작 시 step 0 |

`scripts/sim2sim.py`의 `obs_term()`이 기준 구현입니다. 테스트가 mjlab obs와 수치로 같은지 확인합니다. 순서와 차원, 스케일, `step_dt`, `gait_period`는 ONNX 메타데이터에 들어 있습니다.

실기 runtime은 [shanpenghui/open_duck_mini_runtime](https://github.com/shanpenghui/open_duck_mini_runtime)의 `feature/autostart-preflight` 브랜치를 기준으로 고칩니다. **현재 그 runtime(`scripts/v2_rl_walk_mujoco.py`)과 다른 점** — 그대로 쓰면 동작하지 않습니다:
- **obs**: runtime은 gyro, accelerometer, 관절 위치, `dof_vel * 0.05`, 과거 action 3개, motor target, 발 접촉, imitation phase를 넣습니다(BEST_WALK_ONNX_2 형식). 이 정책은 위 표만 받습니다.
- **action_scale**: fork 기본값은 `-a 0.2`이고, 디버깅 문서의 실행 명령도 `--action_scale 0.2`입니다. 이 정책은 0.25로 학습했으므로 반드시 `--action_scale 0.25`로 실행합니다(ONNX 메타데이터 `action_scale`). 0.2로 돌리면 모든 관절 목표가 20% 작아집니다.
- **projected gravity**: fork는 `raw_imu.py`(BNO055 NDOF 모드, `imu_upside_down`에 따라 axis remap)에서 gyro와 accelerometer를 읽습니다. 쿼터니언을 쓸 수 있으면 `R(q)ᵀ·(0,0,-1)`, accelerometer만 쓴다면 정지 상태 근사치인 `-acc/|acc|`로 만듭니다. 어느 쪽이든 축 방향과 부호를 sim과 맞춰야 합니다. 똑바로 세웠을 때 (0, 0, -1), 앞으로 숙이면 x 성분이 양수가 되는지 실기에서 확인합니다.
- **IMU 필터**: fork는 gyro를 ±5 rad/s로 자르고, 한 step에 2 rad/s 넘게 바뀌면 이전 값을 씁니다. accelerometer는 **한 축이라도 |a| > 9.8이면 이전 값을 씁니다**. 똑바로 서 있으면 z축이 ≈9.8이라 이 조건에 자주 걸리므로, accelerometer로 projected gravity를 만들 거라면 이 필터를 고쳐야 합니다.
- **servo P gain**: fork는 `-p 22`(STS3215 P 계수 레지스터)로 실행합니다. upstream 기본값은 30, HWI 초기값은 32입니다. sim은 kp 13.37 Nm/rad로 고정되어 있는데, 이 값과 레지스터 값의 대응은 알려져 있지 않습니다. 레지스터 값과 강성이 비례한다면 22/30 ≈ 0.73배라 DR의 kp ×0.9–1.1 범위를 벗어납니다. 실기 step response로 확인하고, 필요하면 kp DR 범위를 넓힙니다.
- **head 관절**: fork는 정책 출력 head 목표(인덱스 5–8)에 조이스틱 head 명령을 더합니다(Y 버튼 head 모드). 이 정책은 head도 HOME 근처로 학습했으므로, 걷는 동안 head 명령은 0으로 둡니다.
- **gait clock**: fork에는 이 형식의 clock이 없습니다. 정책 시작 시 step 0에서 시작해 50 Hz마다 1씩 늘리고, 주기는 ONNX 메타데이터 `gait_period`(0.54 s)를 씁니다.
- **속도 clamp**: upstream의 5.24 rad/s 목표 속도 clamp는 fork에서 주석 처리되어 있습니다. 학습 쪽에도 없으니 맞습니다.
- 제어 주기 `-c 50`, D gain `-d 0`(sim kv 0), 관절 순서·`init_pos`는 fork도 upstream과 같습니다(`tests/test_obs_layout.py`).

**실기 사양 (Cereboto 사용자 설명서·디버깅 문서)**
- 총 무게 약 2.2 kg (모델 2.107 kg, 질량 DR ×0.9–1.1 범위 안)
- 전원 2S 18650 배터리. runtime은 servo bus 전압이 `--min_motor_voltage`(6.3 V; 문서는 7.1 V 아래부터 주의) 아래로 떨어지면 토크를 끄고 종료합니다. 전압이 낮으면 STS3215 최대 토크도 줄어듭니다. sim의 effort limit 3.23 Nm은 고정값이므로, 배터리가 닳은 상태에서 넘어지면 이 차이부터 의심합니다.
- 처음 실행할 때는 로봇을 매달거나 손으로 받친 상태에서 `--action_scale`을 낮춰(문서 예: 0.15) 확인한 다음 0.25로 올립니다. 이때 정책 동작은 학습과 다르니, 넘어지지 않는지만 봅니다.
