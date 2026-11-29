# vast.ai에서 학습하기 (로컬 PC에 GPU가 없을 때)

로컬 PC에 NVIDIA GPU가 없으면 vast.ai GPU 인스턴스를 빌려 학습하고, 결과만 로컬로 가져와 확인합니다. 보상, task, sim2sim 확인 방법은 [README.md](README.md)와 같습니다.

```
로컬 PC (CPU)                         vast.ai 인스턴스 (GPU)
  코드 수정, 테스트, sim2sim   ──push──►  학습 (remote/train.sh)
  결과 확인                   ◄──pull──  logs/rsl_rl/...
```

## 로컬 PC 준비

```bash
uv sync --group dev
uv run pytest -q          # GPU 없이 CPU로 돕니다. 첫 실행은 warp 커널 컴파일로 1분 정도
uv run python scripts/check_env.py --stage omni
```
mjlab은 `CUDA_VISIBLE_DEVICES=""`이면 CPU로 돌고, 스크립트와 테스트는 이를 기본값으로 둡니다. 학습만 인스턴스에서 합니다.

## 1. 인스턴스 고르기와 준비

인스턴스 조건: Max CUDA **13.0 이상**(`uv.lock`의 torch가 CUDA 13 빌드), GPU 1장(RTX 4090/3090급이면 충분), 디스크 30 GB 이상. 이미지는 CUDA 기본 이미지면 됩니다. torch는 uv가 설치합니다.

```bash
# 로컬 PC: 코드 올리기 (vast.ai Connect 버튼의 ssh -p <port> <user@host> 값을 사용)
bash remote/sync.sh push root@ssh5.vast.ai 41234
# 인스턴스: 한 번만
ssh -p 41234 root@ssh5.vast.ai
cd ~/openduck_mujoco_rl
bash remote/setup.sh            # uv, GPU·CUDA, EGL(영상), pytest 확인. 마지막에 W&B 로그인 여부를 물음
```
`setup.sh`가 `EGL FAILED`를 출력하면 그 인스턴스에서는 영상 녹화가 안 되니 `VIDEO=False`로 학습합니다.

코드를 고칠 때마다 로컬에서 `sync.sh push`로 다시 올립니다. 인스턴스 쪽 폴더는 `REMOTE_DIR`로 바꿀 수 있습니다(기본 `~/openduck_mujoco_rl`).

## 2. 로깅 (W&B 또는 TensorBoard)

W&B는 계정마다 따로 씁니다. 학습하는 사람이 **자기 API 키**로 인스턴스를 로그인하면, 그 사람 계정에 기록됩니다. 키는 저장소에 들어가지 않습니다.

```bash
bash remote/wandb_login.sh      # 키 붙여넣기 (입력은 화면에 안 보임). setup.sh에서 y를 고르면 자동 실행
```
- 키는 프롬프트에 표시되는 주소(`https://wandb.ai/authorize`)에서 복사합니다. 저장 전에 서버에서 키를 확인하고, 그 머신의 `~/.netrc`(권한 600)에만 저장합니다. 계정을 바꾸려면 다시 실행합니다.
- wandb는 0.28.x로 고정했습니다. rsl-rl-lib 5.4.2가 wandb 0.29부터 없어진 설정(`start_method`)을 넘겨서, 0.29 이상에서는 W&B 로거로 학습을 시작하자마자 오류가 납니다.
- 프롬프트 없이 쓰려면 vast.ai 템플릿의 환경변수에 `WANDB_API_KEY`를 넣습니다. 키 형식이 틀리면 `train.sh`가 TensorBoard로 넘어가지 않고 멈춥니다.
- 팀 계정이나 다른 프로젝트에 기록하려면: `WANDB_USERNAME=<팀 이름> WANDB_PROJECT=<프로젝트> bash remote/train.sh ...` (기본값은 키 주인의 계정, 프로젝트 `open_duck_rl`).

`train.sh`는 시작할 때 `logger: W&B, ...` 또는 `logger: TensorBoard`를 출력합니다. 키가 있으면 W&B, 없으면 TensorBoard이고, `LOGGER=tensorboard`나 `LOGGER=wandb`로 직접 정할 수도 있습니다.
- **W&B**: 지표와 영상, `model_*.pt`, `.onnx`를 학습 중에 계속 업로드하므로 인스턴스를 지워도 남습니다.
- **TensorBoard**: 인스턴스 디스크에만 남으니 지우기 전에 반드시 `sync.sh pull`을 합니다. 보려면 `ssh -p <port> -L 6006:localhost:6006 <user@host>`로 접속한 뒤 인스턴스에서 `uv run tensorboard --logdir logs/rsl_rl`를 실행하고, 로컬 PC 브라우저에서 `localhost:6006`을 엽니다.

## 3. 학습

```bash
tmux new -s duck                # SSH가 끊겨도 학습 유지. 분리 Ctrl-b d, 재접속 tmux attach -t duck
bash remote/train.sh omni       # 2500 iter (OMNI_ITERS로 변경)
```
설정(환경변수): `NUM_ENVS=4096`, `OMNI_ITERS=2500`, `FORWARD_ITERS=2000`, `STAND_ITERS=300`, `VIDEO=True`, `LOGGER`. `train.sh`는 단계를 여러 개 받아 순서대로 실행합니다(`bash remote/train.sh stand forward`).

### 학습이 끝나면 인스턴스 자동 정지 (`AUTO_STOP=1`)
```bash
AUTO_STOP=1 bash remote/train.sh omni
```
- **정지 시점**: 모든 단계가 끝나거나 학습이 실패하면, 60초 뒤 이 인스턴스를 **stop**합니다. Ctrl-C로 직접 중단하면 멈추지 않고, 60초 안에 Ctrl-C를 누르면 정지가 취소됩니다.
- **stop의 의미**: GPU 요금은 멈추지만 디스크는 남고 디스크 요금은 계속 나갑니다. destroy는 하지 않으니, 결과를 받은 뒤 vast.ai 콘솔에서 직접 지웁니다.
- **TensorBoard만 쓴 경우**: 결과가 인스턴스 디스크에만 있습니다. 인스턴스를 다시 켠 뒤 `sync.sh pull`로 받고 나서 지우세요. W&B를 쓰면 학습 중에 이미 올라가 있습니다.
- **필요한 것**: vast.ai가 인스턴스 안에 넣어 주는 `CONTAINER_ID`와 `CONTAINER_API_KEY`를 씁니다. 이 키는 그 인스턴스 하나만 시작·정지·삭제할 수 있어서 계정 API 키가 필요 없습니다([vast.ai 문서](https://docs.vast.ai/guides/instances/docker-environment)). 변수가 없거나 vastai CLI를 설치할 수 없으면 학습을 시작하기 **전에** 멈춥니다.

### 이어 학습 (forward 단계만)

```bash
RESUME=<run 폴더명> FORWARD_ITERS=1000 bash remote/train.sh forward          # 이 디스크의 run을 1000 iter 더
bash remote/wandb_login.sh                                                   # 새 인스턴스라면 먼저 로그인
RESUME_WANDB=<entity>/open_duck_rl/<run_id> FORWARD_ITERS=1000 bash remote/train.sh forward
RESUME_WANDB=<entity>/open_duck_rl/<run_id> RESUME_WANDB_CKPT=model_1500.pt bash remote/train.sh forward
```
- 이어 학습할 때 `*_ITERS`는 총 iteration이 아니라 **추가로 돌릴** iteration 수입니다.
- **`RESUME_WANDB`**: 인스턴스를 지웠거나 다른 인스턴스로 옮겨도, W&B에 올라간 체크포인트로 이어 학습합니다. run 경로는 W&B run 페이지 Overview의 "Run path" 값입니다(`<run_id>`는 날짜 폴더명이 아니라 W&B가 붙인 짧은 ID). 기본은 그 run의 마지막 `model_<N>.pt`이고, 받은 파일은 `logs/rsl_rl/open_duck_velocity/wandb_checkpoints/`에 저장됩니다.
- 이름이 `WANDB_RESUME`가 아닌 것은 wandb가 그 환경변수를 다른 뜻(이어쓰기 모드)으로 쓰기 때문입니다.

## 4. 결과 받기와 확인 (로컬 PC)

```bash
bash remote/sync.sh pull root@ssh5.vast.ai 41234         # 가장 최근 run, 마지막 model_*.pt만, videos/ 제외
ALL=1 bash remote/sync.sh pull root@ssh5.vast.ai 41234   # 모든 run
```
그다음은 [README.md](README.md)의 "3. 확인 (sim2sim)"과 같습니다. 학습 영상은 `sync.sh pull`로 받지 않으니 W&B run 페이지에서 보거나, 로컬에서 `record_sim2sim.py`로 만듭니다.

W&B를 썼다면 로컬 PC에서도 `bash remote/wandb_login.sh`로 같은 계정에 로그인한 뒤, 파일을 받지 않고 바로 볼 수 있습니다:
```bash
uv run play Mjlab-Velocity-Omni-OpenDuck --wandb-run-path <entity>/open_duck_rl/<run_id>
```
