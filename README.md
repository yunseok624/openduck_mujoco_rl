# open_duck_rl

Open Duck Mini v2 순수 RL 보행 학습 (mjlab + RSL-RL PPO). 구조는 [microduck_rl](https://github.com/pollen-robotics/microduck_rl)을, 로봇 MJCF·액추에이터·보상 수치는 [Open_Duck_Playground](https://github.com/apirrone/Open_Duck_Playground)를 따릅니다. 단계 번호는 `openduck_rl_guide_final.md`의 4장과 같습니다.

- mjlab `1.6.0` 고정 (microduck_rl은 1.3.0이라 API가 다름. 올릴 때는 `pytest`부터 확인)
- 학습: vast.ai GPU 인스턴스 (`remote/`) / 확인·sim2sim: 로컬 CPU

## 구조

```
src/open_duck_rl/
  robot/xmls/open_duck_mini_v2.xml   Playground 원본 그대로 (diff 가능하게 수정 안 함)
  robot/xmls/scene_flat_terrain.xml  floor + home 키프레임. sim2sim 전용
  robot/constants.py                 관절 순서, HOME, STS3215 액추에이터, 충돌 설정
  tasks/velocity_env_cfg.py          obs/action/명령/보상/종료/DR 전부 여기 (튜닝은 이 파일)
  tasks/mdp.py                       mjlab에 없는 항만: Playground식 tracking, stand_still, gait phase ...
  tasks/__init__.py                  task 등록 + ONNX 메타데이터
  rl_cfg.py                          PPO 하이퍼파라미터 (mjlab G1 기준)
scripts/
  check_env.py    Step 2: zero/random agent로 보상 항별 크기·부호 확인 (headless, CPU)
  sim2sim.py      Step 3/5: ONNX를 일반 MuJoCo에서 실행. --compare-ckpt로 ONNX==PyTorch 확인
tests/test_obs_layout.py   실기 runtime과의 계약 (관절 순서, HOME, obs 순서, sim2sim obs == mjlab obs)
remote/setup.sh   vast.ai 인스턴스 준비: uv, GPU·CUDA 13, EGL(영상), pytest 확인
remote/train.sh   Step 3/4 학습 (stand | forward | omni)
remote/sync.sh    로컬 PC ↔ 인스턴스: 코드 push, logs pull (ssh + tar)
remote/wandb_login.sh   각자의 W&B API 키로 그 머신을 로그인 (선택)
remote/_wandb.sh        setup/train/wandb_login이 같이 쓰는 W&B 로그인 확인 함수
```

`check_env.py`는 가이드 트리에 없던 파일입니다. Step 2 완료 기준(보상 항의 부호·크기)을 숫자로 확인하려고 추가했습니다.

## 설치 (로컬)

```bash
uv sync --group dev
uv run pytest -q          # 13 passed. 첫 실행은 warp 커널 컴파일로 1분 정도
```
GPU가 없어도 됩니다. mjlab은 `CUDA_VISIBLE_DEVICES=""`이면 CPU로 돌고, 스크립트와 테스트는 이를 기본값으로 둡니다. 학습은 느려서 vast.ai에서 합니다.

## Task

| Task ID | 명령 범위 (vx, vy, wz) | 용도 |
|---|---|---|
| `Mjlab-Stand-Flat-OpenDuck` | 모두 0 | Step 3: 파이프라인 검증 |
| `Mjlab-Velocity-Flat-OpenDuck` | 기본 [0, 0.15], 0, 0 | Step 4: 전진부터, 이후 CLI로 범위 확장 |
| `Mjlab-Velocity-Omni-OpenDuck` | [-0.15, 0.15], [-0.15, 0.15], [-1.0, 1.0] | 전진·후진·좌우·회전을 **처음부터 한 번에** 학습 (아래 "omni 단계") |

명령 범위는 CLI로 넓히고, 앞 단계 run을 이어받습니다. mjlab은 tuple 인자를 **Python 리터럴 하나**로 받으므로(`tyro.conf.UsePythonSyntaxForLiteralCollections`) 따옴표로 감싸야 합니다. `-0.2 0.2`처럼 두 값을 띄어 쓰면 `Unrecognized options` 오류가 납니다.

```bash
# lateral: + 후진, 좌우
uv run train Mjlab-Velocity-Flat-OpenDuck --agent.resume True --agent.load-run <이전 run 폴더명> \
  --env.commands.twist.ranges.lin-vel-x "(-0.15, 0.15)" \
  --env.commands.twist.ranges.lin-vel-y "(-0.2, 0.2)"
# full: + 회전 (Playground 범위). 위 명령에 추가
  --env.commands.twist.ranges.ang-vel-z "(-1.0, 1.0)"
```
단계별 범위 값은 `velocity_env_cfg.py`의 `COMMAND_STAGES`에 있습니다. `check_env.py --stage`와 테스트도 이 값을 씁니다.

## 단계별 실행

**Step 1 (로컬)**: task 동작 확인
```bash
uv run python scripts/check_env.py                    # forward 단계
uv run python scripts/check_env.py --stage stand --dr # DR 경로까지
uv run play Mjlab-Velocity-Flat-OpenDuck --agent zero # viewer로 눈으로 확인
```
기대값: zero agent는 넘어지지 않고(`fell_over: 0`) 보상 항은 양수/작은 음수입니다. random agent는 자주 넘어지고 `action_rate_l2`가 크게 음수입니다.

**학습 환경 (vast.ai)**

인스턴스 고르기: Max CUDA **13.0 이상**(`uv.lock`의 torch가 CUDA 13 빌드), GPU 1장(RTX 4090/3090급이면 충분), 디스크 30 GB 이상. 이미지는 CUDA 기본 이미지면 됩니다. torch는 uv가 설치합니다.

```bash
# 로컬 PC: 코드 올리기 (vast.ai Connect 버튼의 ssh -p <port> <user@host> 값을 사용)
bash remote/sync.sh push root@ssh5.vast.ai 41234
# 인스턴스: 한 번만
ssh -p 41234 root@ssh5.vast.ai
cd ~/openduck_mujoco_rl
bash remote/setup.sh            # "EGL ok"와 "13 passed" 확인. 마지막에 W&B 로그인 여부를 물음
```
`setup.sh`가 `EGL FAILED`를 출력하면 그 인스턴스에서는 영상 녹화가 안 되니 `VIDEO=False`로 학습합니다.

**로깅 (W&B 또는 TensorBoard)**

W&B는 계정마다 따로 씁니다. 학습하는 사람이 **자기 API 키**로 인스턴스를 로그인하면, 그 사람 계정에 기록됩니다. 키는 저장소에 들어가지 않습니다.

```bash
bash remote/wandb_login.sh      # 키 붙여넣기 (입력은 화면에 안 보임). setup.sh에서 y를 고르면 자동 실행
```
- 키는 프롬프트에 표시되는 주소(`https://wandb.ai/authorize`)에서 복사합니다. 저장 전에 서버에서 키를 확인하고, 그 머신의 `~/.netrc`(권한 600)에만 저장합니다. 계정을 바꾸려면 다시 실행합니다.
- wandb는 0.28.x로 고정했습니다. mjlab이 고정한 rsl-rl-lib 5.4.2가 wandb 0.29부터 없어진 설정(`start_method`)을 넘겨서, 0.29 이상에서는 W&B 로거로 학습을 시작하자마자 오류가 납니다.
- 프롬프트 없이 쓰려면 vast.ai 템플릿의 환경변수에 `WANDB_API_KEY`를 넣습니다. 키 형식이 틀리면 `train.sh`가 TensorBoard로 넘어가지 않고 멈춥니다.
- 팀 계정이나 다른 프로젝트에 기록하려면: `WANDB_USERNAME=<팀 이름> WANDB_PROJECT=<프로젝트> bash remote/train.sh ...` (기본값은 키 주인의 계정, 프로젝트 `open_duck_rl`).

`train.sh`는 시작할 때 `logger: W&B, project ..., entity ...` 또는 `logger: TensorBoard`를 출력합니다. 키가 있으면 W&B, 없으면 TensorBoard이고, `LOGGER=tensorboard`나 `LOGGER=wandb`로 직접 정할 수도 있습니다. W&B는 지표와 영상, `model_*.pt`, `.onnx`를 학습 중에 계속 업로드하므로 인스턴스를 지워도 남습니다. TensorBoard는 인스턴스 디스크에만 남으니 지우기 전에 반드시 `sync.sh pull`을 합니다. TensorBoard를 보려면 `ssh -p <port> -L 6006:localhost:6006 <user@host>`로 접속한 뒤 인스턴스에서 `uv run tensorboard --logdir logs/rsl_rl`를 실행하고, 로컬 PC 브라우저에서 `localhost:6006`을 엽니다.

**Step 2 (vast.ai)**: Stand(명령 0, 300 iter)
```bash
tmux new -s duck                # SSH가 끊겨도 학습 유지. 분리 Ctrl-b d, 재접속 tmux attach -t duck
bash remote/train.sh stand
```
로컬 PC에서 결과를 받아 sim2sim으로 확인합니다:
```bash
bash remote/sync.sh pull root@ssh5.vast.ai 41234   # videos/ 폴더는 받지 않습니다 (W&B에 있음)
uv run python scripts/sim2sim.py logs/rsl_rl/open_duck_stand/<run>/<run>.onnx --headless --duration 10 \
  --compare-ckpt logs/rsl_rl/open_duck_stand/<run>/model_299.pt
uv run python scripts/sim2sim.py logs/rsl_rl/open_duck_stand/<run>/<run>.onnx      # viewer
```
완료 기준은 `survived: yes`와 `[compare] PASS`입니다. PASS는 ONNX 안에 obs 정규화가 들어 있고 PyTorch 출력과 같다는 뜻입니다.

**Step 3 (vast.ai)**: forward(vx 0–0.15 m/s, 2000 iter)
```bash
bash remote/train.sh forward
RESUME=<run 폴더명> FORWARD_ITERS=2000 bash remote/train.sh forward   # 이 디스크의 run을 2000 iter 더
```
`train.sh`는 단계를 여러 개 받아 순서대로 실행합니다(`bash remote/train.sh stand forward`). 이어서 학습할 때 `*_ITERS`는 총 iteration이 아니라 **추가로 돌릴** iteration 수입니다.

**학습이 끝나면 인스턴스 자동 정지 (`AUTO_STOP=1`)**
```bash
AUTO_STOP=1 bash remote/train.sh stand forward
```
- **정지 시점**: 모든 단계가 끝나거나 학습이 실패하면, 60초 뒤 이 인스턴스를 **stop**합니다. Ctrl-C로 직접 중단하면 멈추지 않고, 60초 안에 Ctrl-C를 누르면 정지가 취소됩니다.
- **stop의 의미**: GPU 요금은 멈추지만 디스크는 남고 디스크 요금은 계속 나갑니다. destroy는 하지 않으니, 결과를 받은 뒤 vast.ai 콘솔에서 직접 지웁니다.
- **TensorBoard만 쓴 경우**: 결과가 인스턴스 디스크에만 있습니다. 인스턴스를 다시 켠 뒤 `sync.sh pull`로 받고 나서 지우세요. W&B를 쓰면 학습 중에 이미 올라가 있습니다.
- **필요한 것**: vast.ai가 인스턴스 안에 넣어 주는 `CONTAINER_ID`와 `CONTAINER_API_KEY`를 씁니다. 이 키는 그 인스턴스 하나만 시작·정지·삭제할 수 있어서 계정 API 키가 필요 없습니다([vast.ai 문서](https://docs.vast.ai/guides/instances/docker-environment)). 변수가 없거나 vastai CLI를 설치할 수 없으면 학습을 시작하기 **전에** 멈춥니다.

**새 인스턴스에서 W&B 체크포인트로 이어 학습 (`RESUME_WANDB`)**

인스턴스를 지웠거나 다른 인스턴스로 옮겨도, W&B에 올라간 체크포인트로 이어 학습할 수 있습니다.
```bash
bash remote/wandb_login.sh      # 새 인스턴스라면 먼저 로그인
RESUME_WANDB=<entity>/open_duck_rl/<run_id> FORWARD_ITERS=2000 bash remote/train.sh forward
RESUME_WANDB=<entity>/open_duck_rl/<run_id> RESUME_WANDB_CKPT=model_1500.pt bash remote/train.sh forward  # 특정 체크포인트
```
- **run 경로**: W&B run 페이지 Overview의 "Run path"에 있는 값입니다. `<run_id>`는 run 이름(날짜 폴더명)이 아니라 W&B가 붙인 짧은 ID입니다.
- **체크포인트**: 기본은 그 run의 가장 마지막 `model_<N>.pt`를 받습니다. 받은 파일은 `logs/rsl_rl/open_duck_velocity/wandb_checkpoints/`에 저장됩니다.
- **변수 이름**: wandb가 이미 `WANDB_RESUME`라는 환경변수를 다른 뜻(이어쓰기 모드)으로 쓰기 때문에, 이름을 `RESUME_WANDB`로 정했습니다.
볼 지표는 `Episode_Termination/fell_over`(→0), `Train/mean_episode_length`(→약 430), `Episode_Reward/track_lin_vel_xy`(↑)입니다. 학습 중에는 에피소드를 평균 10초마다 무작위로 끝내므로(아래 "무작위 재시작") 에피소드 길이는 넘어지지 않아도 1000(20초)이 아니라 약 430에서 멈춥니다. 넘어지는지는 `fell_over`로 판단합니다. 영상은 인스턴스의 `logs/rsl_rl/open_duck_velocity/<run>/videos/train/`에 저장되고, W&B를 쓰면 run 페이지에도 올라갑니다. `sync.sh pull`은 영상을 받지 않으므로 로컬에서는 W&B에서 봅니다. 증상이 보이면 `velocity_env_cfg.py`의 보상 가중치를 고칩니다(가이드 Step 4 표 참고). 토끼뜀이 나오면 `USE_GAIT_PHASE = True`로 켭니다. obs에 gait clock이 추가되고, 좌우 발 교대 보상이 붙습니다. 코드를 고쳤으면 `sync.sh push`로 다시 올립니다.

lateral/full 단계는 `remote/train.sh`에 넣지 않았습니다(필요하면 위 Task 절의 CLI 범위 인자로 직접 실행). 4방향 보행은 아래 omni 단계로 학습합니다.

**omni 단계 (전진·후진·좌우·회전)**
```bash
bash remote/train.sh omni                   # 처음부터 2500 iter (OMNI_ITERS로 변경)
AUTO_STOP=1 OMNI_ITERS=4000 bash remote/train.sh omni
```
- **처음부터 학습합니다.** forward 체크포인트를 이어받지 않습니다. mjlab이 체크포인트의 step 카운터를 복원해서 action_rate 커리큘럼이 시작부터 −1.0이 되고, forward 정책의 탐색 std(약 0.05)도 새 동작 학습에 너무 작습니다. `RESUME`/`RESUME_WANDB`를 같이 주면 `train.sh`가 멈춥니다.
- **명령 범위는 고정입니다** (vx ±0.15, vy ±0.15, wz ±1.0). 단계적으로 넓히지 않습니다(microduck_rl과 같은 방식). 환경의 15%는 "직진 0, 제자리 회전만" 명령(|wz| 0.1~1.0)을 받습니다.
- **omni에서만 바뀌는 보상** (forward/lateral/full은 그대로):

| 항목 | forward | omni | 이유 |
|---|---|---|---|
| 선속도 추종 | `track_lin_vel_xy`, 옆 오차 ±0.1 m/s 무료, std 0.1 | `track_lin_vel_xy_filtered`: 0.4초 저역통과 속도, 무료 구간 없음, std 0.07 | 옆걸음 명령을 무시하지 못하게. 걸음 흔들림은 필터가 흡수 |
| 회전 추종 std | 0.1 | 0.25 | 처음부터 회전을 배울 때 gradient가 사라지지 않게 |
| 고관절 자세 | `joint_deviation_hip` L1 −1.0 | `leg_posture` Gaussian +1.0, 다리 10개 관절 전체 (보행 std: yaw 0.3, roll 0.08, hip_pitch·knee 0.4, ankle 0.35) | 옆걸음의 hip_roll, 회전의 hip_yaw를 벌하지 않게 |
| 발바닥 고정 방향 (팔자·안짱걸음) | 없음 | `foot_yaw_bias` −1.0: 몸통 기준 밑창 방향의 1초 이동평균(EMA)에 L1, **접지 중인 발만** 갱신 | 걸음 중 방향 변화는 공짜, 디딜 때의 고정 toe 각도만 벌점. 스윙 중 반대로 돌려 상쇄하지 못하게 접지 조건. 6.7°에서 step당 0.23 |
| 디딘 발바닥 기울기 | 없음 | `feet_flat` −5.0: 접지 발의 밑창 기울기 sin² (스윙 발은 공짜) | 발목에 roll 축이 없어 밑창 roll = 몸통 roll + hip_roll. 바깥 날로 서는 것(+6°)과 몸통 roll 겨냥. 현 걸음에서 step당 0.06~0.09 |

  값은 모두 `velocity_env_cfg.py`의 `OMNI_*`, `LEG_POSTURE_*`, `FOOT_YAW_BIAS_*`, `FEET_FLAT_WEIGHT` 상수입니다.
- **볼 지표**: `Episode_Reward/track_lin_vel_xy`, `track_ang_vel_z`, `leg_posture`, `foot_yaw_bias`, `feet_flat`, `Metrics/twist/error_vel_xy`, `error_vel_yaw`. 후진·옆걸음에서 발이 서로 부딪치면 `feet_distance`(−1.0, 최소 170 mm)와 `foot_height`를 먼저 의심합니다.
- 결과는 `logs/rsl_rl/open_duck_omni/`에 저장됩니다. 이 정책은 관측 형식이 같아서 런타임 계약(`test_obs_layout.py`)은 그대로입니다.

학습된 정책은 로컬에서도 볼 수 있습니다: `uv run play Mjlab-Velocity-Flat-OpenDuck --checkpoint-file <model.pt>`. W&B를 썼다면 로컬 PC에서도 `bash remote/wandb_login.sh`로 같은 계정에 로그인한 뒤 `--wandb-run-path <entity>/open_duck_rl/<run_id>`로 파일을 받지 않고 바로 볼 수 있습니다. play도 기본은 전진 범위이므로, 넓힌 범위로 보려면 학습 때와 같은 `--env.commands.twist.ranges...` 인자를 붙입니다.

**Step 4 (로컬)**: 명령을 바꿔 가며 sim2sim을 돌립니다.
```bash
uv run python scripts/sim2sim.py <run>.onnx --headless --cmd 0.1 0 0 --compare-ckpt <model.pt>
uv run python scripts/sim2sim.py <run>.onnx    # ↑↓ vx, ←→ vy, Q/E yaw, Space 정지, Backspace 리셋
```

**Step 5 (Phase 2)**: `velocity_env_cfg.py` 맨 위에서 `ENABLE_DR = True`로 바꾸고, `DR_*` 항목을 하나씩 켜며 재학습합니다. 값은 Playground `randomize.py`·`joystick.py`에서 가져왔습니다(마찰 0.5–1.0, 질량 ×0.9–1.1, 토르소 CoM ±5 cm, kp ×0.9–1.1, encoder bias ±0.03, action/IMU 지연 0–2 step, push). 백래시와 BAM 액추에이터 모델은 아직 넣지 않았습니다.

**Step 6**: 아래 계약에 맞춰 실기 runtime fork([shanpenghui/open_duck_mini_runtime](https://github.com/shanpenghui/open_duck_mini_runtime), 디버깅 문서가 권하는 `feature/autostart-preflight` 브랜치)를 고칩니다.

## 실기 runtime과의 계약 (`tests/test_obs_layout.py`)

- 제어 50 Hz. 목표 위치 = `HOME + 0.25 * action`. action 14개, 순서는 아래 관절 순서
- 관절 순서와 HOME: runtime `HWI.joints`, `init_pos`와 같음 (테스트로 고정)
  `left_hip_yaw, left_hip_roll, left_hip_pitch, left_knee, left_ankle, neck_pitch, head_pitch, head_yaw, head_roll, right_hip_yaw, ..., right_ankle`
- actor obs 51차원. 정규화는 ONNX 안에 있으므로 **raw 값**을 넣습니다.

| 순서 | 항 | 차원 | 실기에서 |
|---|---|---|---|
| 1 | `base_ang_vel` | 3 | IMU gyro (rad/s, IMU 프레임) |
| 2 | `projected_gravity` | 3 | 몸통 기준 중력 단위벡터. 똑바로 서면 (0, 0, -1) |
| 3 | `joint_pos` | 14 | 현재 위치 − HOME |
| 4 | `joint_vel` | 14 | 관절 속도 (rad/s, **스케일 없음**) |
| 5 | `actions` | 14 | 직전 정책 출력 (0.25 곱하기 전) |
| 6 | `command` | 3 | vx, vy, wz |
| (7) | `gait_phase` | 2 | `USE_GAIT_PHASE`일 때만: sin, cos(2π·step·0.02/period) |

`scripts/sim2sim.py`의 `obs_term()`이 기준 구현입니다. 테스트가 mjlab obs와 수치로 같은지 확인합니다. 순서와 차원, 스케일, `step_dt`, `gait_period`는 ONNX 메타데이터에 들어 있습니다.

**현재 runtime fork(`scripts/v2_rl_walk_mujoco.py`)와 다른 점**: 그대로 쓰면 동작하지 않습니다. 아래는 `feature/autostart-preflight` 브랜치 기준입니다.
- **obs**: runtime은 gyro, accelerometer, 관절 위치, `dof_vel * 0.05`, 과거 action 3개, motor target, 발 접촉, imitation phase를 넣습니다(BEST_WALK_ONNX_2 형식). 이 정책은 위 표만 받습니다.
- **action_scale**: fork 기본값은 `-a 0.2`이고, 디버깅 문서의 실행 명령도 `--action_scale 0.2`입니다. 이 정책은 0.25로 학습했으므로 반드시 `--action_scale 0.25`로 실행합니다(ONNX 메타데이터 `action_scale`). 0.2로 돌리면 모든 관절 목표가 20% 작아집니다.
- **projected gravity**: fork는 `raw_imu.py`(BNO055 NDOF 모드, `imu_upside_down`에 따라 axis remap)에서 gyro와 accelerometer를 읽습니다. 쿼터니언을 쓸 수 있으면 `R(q)ᵀ·(0,0,-1)`, accelerometer만 쓴다면 정지 상태 근사치인 `-acc/|acc|`로 만듭니다. 어느 쪽이든 축 방향과 부호를 sim과 맞춰야 합니다(가이드 Step 7.4). 똑바로 세웠을 때 (0, 0, -1), 앞으로 숙이면 x 성분이 양수가 되는지 실기에서 확인합니다.
- **IMU 필터**: fork는 gyro를 ±5 rad/s로 자르고, 한 step에 2 rad/s 넘게 바뀌면 이전 값을 씁니다. accelerometer는 **한 축이라도 |a| > 9.8이면 이전 값을 씁니다**. 똑바로 서 있으면 z축이 ≈9.8이라 이 조건에 자주 걸리므로, accelerometer로 projected gravity를 만들 거라면 이 필터를 고쳐야 합니다.
- **servo P gain**: fork는 `-p 22`(STS3215 P 계수 레지스터)로 실행합니다. upstream 기본값은 30, HWI 초기값은 32입니다. sim은 Playground의 kp 13.37 Nm/rad로 고정되어 있는데, 이 값과 레지스터 값의 대응은 Playground/runtime 어디에도 적혀 있지 않습니다. 레지스터 값과 강성이 비례한다면 22/30 ≈ 0.73배라 DR의 kp ×0.9–1.1 범위를 벗어납니다. Phase 2에서 실기 step response로 확인하고, 필요하면 kp DR 범위를 넓힙니다.
- **head 관절**: fork는 정책 출력 head 목표(인덱스 5–8)에 조이스틱 head 명령을 더합니다(Y 버튼 head 모드). 이 정책은 head도 HOME 근처로 학습했으므로, 걷는 동안 head 명령은 0으로 둡니다.
- **속도 clamp**: upstream의 5.24 rad/s 목표 속도 clamp는 fork에서 주석 처리되어 있습니다. 학습 쪽에도 없으니 맞습니다.
- 제어 주기 `-c 50`, D gain `-d 0`(sim kv 0), 관절 순서·`init_pos`는 fork도 upstream과 같습니다(`tests/test_obs_layout.py`).

**실기 사양 (Cereboto 사용자 설명서·디버깅 문서)**
- 총 무게 약 2.2 kg (모델 2.107 kg, 질량 DR ×0.9–1.1 범위 안)
- 전원 2S 18650 배터리. runtime은 servo bus 전압이 `--min_motor_voltage`(6.3 V; 문서는 7.1 V 아래부터 주의) 아래로 떨어지면 토크를 끄고 종료합니다. 전압이 낮으면 STS3215 최대 토크도 줄어듭니다. sim의 effort limit 3.23 Nm은 고정값이므로, 배터리가 닳은 상태에서 넘어지면 이 차이부터 의심합니다.
- 처음 실행할 때는 로봇을 매달거나 손으로 받친 상태에서 `--action_scale`을 낮춰(문서 예: 0.15) 확인한 다음 0.25로 올립니다. 이때 정책 동작은 학습과 다르니, 넘어지지 않는지만 봅니다.

## 가이드와 다르게 정한 것

- **tracking 보상**: mjlab 내장 대신 Playground 수식을 옮겼습니다. 내장 항은 z속도와 roll/pitch 각속도까지 exp 안에서 벌하고, 횡방향 허용폭이 없습니다. std=0.1에서는 오리의 좌우 흔들림을 강하게 벌합니다.
- **명령 범위 확장**: 가이드대로 CLI 인자로 넓힙니다. 처음에 단계별 task를 따로 등록했던 것은 tuple을 `-0.2 0.2`로 넘겨 실패한 것을 mjlab 버그로 잘못 판단했기 때문이고, 지금은 제거했습니다.
- **무작위 재시작** (`RANDOM_RESET_MEAN_S = 10`): 학습 중에만 매 스텝 작은 확률로 에피소드를 "시간 초과"로 끝냅니다(평균 10초). 정책이 서는 법을 배우면 모든 env가 같은 순간에 20초를 채우고 다 같이 재시작하게 되는데, 그 사이에는 학습 데이터에 "막 시작한 자세"가 없어서 정책이 시작 직후 자세를 바로잡는 법을 잊습니다. 첫 Stand 학습에서 `model_200`은 무작위 시작 256개 중 0개, `model_299`는 85개가 넘어졌습니다. 시간 초과로 처리하므로 보상과 학습 목표는 같고, play/sim2sim에는 적용하지 않습니다. 0으로 두면 끕니다.
- **종료 조건**: 충돌 geom이 발바닥 두 개뿐이라 몸통이 바닥을 통과할 수 있습니다. 그래서 기울기 43°(Isaac open-duck-isaac-lab / openduck_v2_ws와 같은 0.75 rad, 이전 60°)와 base 높이 0.08 m(HOME 0.16 m) 두 조건을 둡니다. `sim2sim.py`의 넘어짐 판정도 43°입니다.
- **gait phase는 기본으로 켭니다** (`USE_GAIT_PHASE = True`). 주기 0.54 s, duty 0.58(양발 지지 약 16%)로 openduck_v2_ws `straight_v6`와 같은 값입니다. actor obs 끝에 `gait_phase` 2개가 붙으므로 runtime도 같은 clock을 넣어야 합니다.
- **발 높이 보상** (`foot_height`, +1.5): 스윙 발의 밑창 높이에 대한 Gaussian(목표 2 cm, std 1 cm, 두 발 평균)입니다. 스윙 여부는 gait clock으로 정하므로, 스윙 구간에 발을 바닥에 두면 거의 0점입니다. mjlab `feet_clearance`/`feet_swing_height`는 미터 단위라 추종의 0.1~0.2% 크기에 그쳐 정책이 무시했기 때문에 교체했습니다.
