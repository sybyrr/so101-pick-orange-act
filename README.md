# SO-101 Pick-and-Place with Imitation Learning in Simulation

[![English](https://img.shields.io/badge/Language-English-blue)](README.en.md)
[![Korean](https://img.shields.io/badge/Language-Korean-red)](README.md)

🏆 2026년 2학기 AIKU Conference **2등 수상**

SO-101 로봇 팔이 카메라 영상과 관절 각도만 보고 오렌지 3개를 접시로 옮기도록, Isaac Sim 시뮬레이션에서 ACT policy를 학습한 프로젝트입니다.
고려대학교 딥러닝 학회 AIKU의 2026년 2학기 팀 프로젝트로, 로봇 하드웨어를 맡은 HandS와 함께 진행했습니다.

이 repo는 시뮬레이션에서 policy를 학습하고 평가한 과정을 다루며, 아래 결과는 모두 시뮬레이션에서 측정한 값입니다. 실제 로봇으로 옮기는 단계(sim-to-real)는 별도 저장소에서 진행할 예정입니다.

## Task

<img src="assets/task.png" width="820" alt="카메라 영상과 관절 각도를 받아 관절 목표를 출력하는 policy">

- **입력:** 앞쪽 카메라와 손목 카메라의 영상, 관절 각도 6개
- **출력:** 앞으로 50 step 동안의 관절 목표. 25 step을 실행한 뒤 새 영상을 보고 다시 예측합니다. 1 step은 1/60초입니다.
- **성공 기준:** 30초 안에 오렌지 3개가 모두 접시 위에 있고, gripper가 오렌지에서 10 cm 넘게 떨어진 상태를 1초 동안 유지해야 합니다. 오렌지의 위치는 매번 무작위로 바뀝니다.

학습은 공개된 [사람 시범 100개](https://huggingface.co/datasets/edge-inference/cohab-so101-pick-orange-dataset)에서 시작했습니다. 사람이 시뮬레이션 속 로봇을 원격 조종한 데이터입니다.

## 결과

| Baseline | Teacher | Student |
|:---:|:---:|:---:|
| <img src="assets/baseline.gif" width="240" alt="baseline이 오렌지를 놓치고 멈추는 장면"> | <img src="assets/teacher.gif" width="240" alt="멈춘 뒤 recovery policy가 이어받는 장면"> | <img src="assets/student.gif" width="240" alt="student가 오렌지 3개를 옮기는 장면"> |
| 오렌지를 놓친 뒤 끝까지 멈춰 있음 | 멈추면 다른 policy가 이어받아 성공 | Baseline과 같은 배치에서 성공 |

| Policy | 성공률 | 성공 / 시행 | 95% 신뢰구간 |
|---|:---:|:---:|:---:|
| **Baseline:** 사람 시범만 학습한 ACT | 62.0% | 186 / 300 | 56–67% |
| **Teacher:** policy 2개를 교대로 사용 | **94.3%** | 283 / 300 | 91–96% |
| **Student:** policy 1개만 사용 | **93.0%** | 93 / 100 | 86–97% |

Teacher는 구성을 고를 때 쓰지 않은 새로운 배치 500개에서도 480번(96.0%) 성공했습니다.

단계마다 하나씩 더하면서 측정한 결과입니다. 세 번째 열은 오렌지 900개 중 첫 시도에 집어 올린 개수입니다.

| Step | 더한 것 | 첫 시도에 집은 오렌지 | 성공 / 시행 | 성공률 |
|:---:|---|:---:|:---:|:---:|
| - | Baseline | 621 / 900 | 186 / 300 | 62.0% |
| 1 | 교정 시범, 앞쪽 카메라 augmentation | 737 / 900 | 231 / 300 | 77.0% |
| 2 | Dropout 없이 학습 | 804 / 900 | 259 / 300 | 86.3% |
| 3 | 멈추면 recovery policy로 교대 | 798 / 900 | 262 / 300 | 87.3% |
| 3 | 멈춤 감지 보강, 오렌지를 잡고 멈추면 놓기 | 818 / 900 | 267 / 300 | 89.0% |
| 3 | 접시의 빈 자리에 놓기 | 830 / 900 | 274 / 300 | 91.3% |
| 3 | Main policy에 weight EMA 적용 | 858 / 900 | 283 / 300 | 94.3% |
| 4 | Student 하나로 distillation | - | 93 / 100 | 93.0% |

- **평가 방법:** Baseline부터 Step 3까지는 학습 seed 6개로 만든 policy를 각각 배치 50개에서 실행했습니다(서로 다른 배치는 100개). Student는 학습 seed 1개로 같은 배치 100개에서 실행했습니다.
- **같은 배치끼리의 비교:** 300번 중 Teacher만 성공한 경우가 108번, Baseline만 성공한 경우가 11번이었습니다(McNemar 검정, p < 0.001).
- **반복 측정:** 시뮬레이터는 같은 조건에서도 결과가 조금씩 달라집니다. Teacher를 같은 배치에서 한 번 더 평가하면 276 / 300(92.0%)이었습니다. Step 3의 각 줄은 차이가 3~9번이라 하나씩 떼어서는 효과를 확신하기 어렵습니다.

<details>
<summary><b>Vision encoder 비교</b></summary>
<br>

ACT의 vision encoder인 ResNet18을 DINOv2로 바꾸어 비교했습니다. 사람 시범만으로 dropout 없이 학습한 policy 2개를 같은 배치 50개에서 평가했습니다. DINOv2에서 더 나은 결과가 나오지 않아 ResNet18을 그대로 썼습니다. 코드는 [팀원의 저장소](https://github.com/Heineeee/aiku-hands/tree/ad795e1f910ce614932843fd3ee34ad98f4eb086/src/aiku_hands/policies/act_vit)에 있습니다.

| Vision encoder | 성공 / 시행 |
|---|:---:|
| **ResNet18 (사용)** | **69 / 100** |
| DINOv2 ViT-S/14, fine-tuning | 61 / 100 |
| DINOv2 ViT-S/14, 고정 | 48 / 100 |

</details>

## 핵심 Challenge

- **조금만 어긋나도 놓침:** 같은 팔 동작을 재생하면서 오렌지만 옮겨 보면, 1 cm 어긋났을 때는 88%를 들어 올리지만 3 cm 어긋나면 12%만 들어 올립니다.
- **한 번 놓치면 멈춤:** 사람 시범에는 실수를 되돌리는 장면이 거의 없습니다. 그래서 policy는 오렌지를 놓친 뒤 다시 집으러 가지 못합니다. Baseline이 실패한 114번 중 69번(61%)은 시간이 끝날 때까지 멈춰 있었습니다.
- **학습할 때마다 달라지는 성능:** 같은 설정으로 학습해도 seed에 따라 50번 중 23번에서 36번까지 성공 횟수가 달라집니다. 작은 평가로는 개선과 우연을 구별하기 어렵습니다.

## 핵심 설계

실패하는 장면을 먼저 분석하고, **놓치는 횟수를 줄이고(Step 1, 2), 놓쳐도 회복하게 한 뒤(Step 3), policy 하나로 합치는(Step 4)** 순서로 설계했습니다.

<img src="assets/method.png" width="820" alt="네 step으로 이루어진 전체 과정">

### Step 1. 실패하는 순간의 교정 시범 모으기

Baseline을 시뮬레이션에서 실행하다가 실수가 나오면 스크립트가 잠깐 이어받아 바로잡고, 그 구간을 학습 데이터에 더합니다. Policy가 실제로 마주치는 상태에서 정답을 모으는 DAgger의 방식입니다.

<img src="assets/correction.gif" width="480" alt="gripper를 닫기 직전에 오렌지 위로 위치를 맞추는 교정">

*Gripper를 닫기 직전에 오렌지 쪽으로 위치를 맞추는 교정 (6배 느린 화면)*

- **교정 구간 262개:** 닫기 전에 위치 맞추기 149개, 놓친 오렌지 다시 집기 94개, 접시 안쪽에 놓기 19개입니다. 스크립트는 시뮬레이터의 오렌지 좌표를 보고 움직이지만, policy에는 이 좌표를 주지 않습니다.
- **Policy가 스스로 움직인 구간 190개:** 같은 실행에서 policy가 잘한 구간도 함께 학습합니다. 끝내 실패한 실행의 구간은 뺐습니다.
- **Sampling 비율:** 교정 구간은 짧고 적어서, 매 epoch의 절반을 차지하도록 비율을 고정합니다.
- **Augmentation:** 앞쪽 카메라는 위치가 매번 조금씩 바뀌므로, 앞쪽 영상만 조금씩 옮기고 돌려서 학습합니다.

### Step 2. Dropout 없이 학습하기

ACT는 dropout 0.1로 학습하고, 추론할 때는 dropout을 끕니다. 이 차이 때문에 학습 때와 다른 위치를 예측하는 문제가 있었습니다.

- **증상:** 가장 먼 오렌지를 처음 집을 때, gripper가 늘 한쪽으로 치우친 곳에서 닫혔습니다(중앙값 13.8 mm).
- **원인 확인:** 학습이 끝난 policy에 dropout을 다시 켜고 여러 번 예측해 평균했더니 치우침이 0.0 mm가 되었습니다.
- **해결:** Dropout을 0으로 두고 다시 학습했습니다. 치우침은 0.6 mm로 줄었고, 20 mm 넘게 빗나간 횟수는 110번에서 8번이 되었습니다.

### Step 3. 멈추면 recovery policy가 이어받기

그래도 놓치는 경우를 위해, 멈춘 상황에서 회복하는 동작만 따로 학습한 recovery policy를 둡니다. 두 policy와 아래 규칙을 합친 것이 Teacher입니다.

<img src="assets/recovery.gif" width="480" alt="멈춘 자세에서 오렌지를 다시 집어 접시에 놓는 시범">

*Recovery policy가 학습한 시범: 멈춘 자세에서 시작해 오렌지 하나를 접시에 놓음 (2배 느린 화면)*

- **Recovery policy:** Policy가 멈췄던 장면을 다시 만들고, 스크립트가 사람 시범의 집는 동작을 이용해 오렌지 하나를 옮긴 구간 197개를 모았습니다. 이 구간과 사람 시범을 절반씩 섞어 학습합니다.
- **멈춤 감지:** 아무것도 잡지 못했는데 gripper가 같은 자리에 계속 머물거나, 팔을 접고 있으면 교대합니다. 오렌지 하나를 옮기면 main policy로 돌아갑니다.
- **놓기 규칙:** 오렌지를 잡은 상태로 멈추면 gripper를 엽니다. 놓으려는 자리에 다른 오렌지가 있으면 접시의 빈 자리로 옮겨서 놓습니다.
- **Weight EMA:** Main policy는 학습 중 weight의 이동 평균(EMA)을 사용합니다.

멈춤 감지와 규칙도 카메라 영상, 관절 각도, 지금까지 보낸 명령만 사용합니다.

### Step 4. Teacher를 policy 하나로 합치기

Teacher는 policy 2개와 규칙이 필요해 실제 로봇에 쓰기에는 복잡합니다. Teacher의 동작을 데이터로 만들어 policy 하나에 학습시킵니다.

- **데이터:** Teacher를 새로운 배치 500개에서 실행하고, 멈춰 있던 시간을 잘라 내어 동작 구간 516개를 만들었습니다.
- **학습:** Step 1의 데이터에 이 구간을 1/3 비율로 더해 ACT 하나를 처음부터 학습합니다. 설정은 main policy와 같습니다.

코드는 [`sim/collect.py`](sim/collect.py)와 [`sim/experts/`](sim/experts)(교정 시범), [`sampling.py`](pick_orange/sampling.py)(sampling 비율), [`teacher.py`](pick_orange/teacher.py)와 [`placing.py`](pick_orange/placing.py)(Step 3의 교대와 규칙), 학습 설정은 [`configs/`](configs)를 참고해 주세요.

## Contribution & Limitations

**Contribution**

- Baseline의 실패를 분석하고, Step 1~3의 교정 시범 수집, 학습 방법, policy 교대와 규칙을 설계하고 구현했습니다. 같은 배치에서 성공률이 62.0%에서 94.3%로 올랐습니다.
- Baseline과 평가 환경, Step 4의 distillation, vision encoder 비교는 AIKU 팀원들이, 실제 로봇의 제작과 수리는 HandS가 맡았습니다. 팀 저장소는 [ChanLumerico/aiku-hands](https://github.com/ChanLumerico/aiku-hands)입니다.

**Limitations**

- **실제 로봇 성능:** 실제 로봇에서는 시뮬레이션의 동작을 재생하는 것까지만 확인했고, 성공률은 측정하지 않았습니다.
- **남은 실패:** Teacher가 실패한 17번 중 12번은 오렌지가 팔이 닿지 않는 곳으로 튕겨 나간 경우였습니다.

## 실행법

학습과 시뮬레이션에 서로 다른 Python 환경을 씁니다. Policy 하나를 학습하는 데 RTX 4090에서 약 1시간, RTX 5060 Ti 16GB에서 약 2시간 20분이 걸립니다.

- **학습 환경:** Python 3.12, `pip install -r requirements.txt`
- **시뮬레이션 환경:** [LeIsaac](https://github.com/LightwheelAI/leisaac) 0.4.0 (Isaac Sim 5.1, Isaac Lab 2.3)

```bash
# 사람 시범
hf download edge-inference/cohab-so101-pick-orange-dataset --repo-type dataset --local-dir data/cohab_orange
# 교정 시범: 아래 링크에서 zip 6개를 받아 data/에 풀기 (4.8 GB)

# 학습 (학습 환경)
python scripts/train.py configs/baseline.yaml --seed 3000
python scripts/train.py configs/main.yaml --seed 3000
python scripts/train.py configs/recovery.yaml --seed 3000

# Teacher 실행 (학습 환경, 켜 두고 다음 명령 실행)
python sim/policy_server.py \
    --policy runs/main_s3000/checkpoints/040000/pretrained_model_ema \
    --recovery runs/recovery_s3000/checkpoints/040000/pretrained_model

# 배치 50개에서 평가 (시뮬레이션 환경, --video_dir를 더하면 영상 저장)
python sim/evaluate.py --episodes 50 --seed 61000 --out results/teacher.jsonl

# 성공률과 신뢰구간, 같은 배치에서 baseline과 비교
python scripts/summarize.py results/teacher.jsonl --baseline results/baseline.jsonl
```

- **교정 시범:** [Google Drive](https://drive.google.com/drive/folders/1Yem5BZfYdOxKQprF07LOt2BMDU9yuZtl)에 있습니다. 직접 모으려면 [`collect.py`](sim/collect.py)와 [`build_dataset.py`](scripts/build_dataset.py)를 사용해 주세요. 공개한 데이터를 만들 때 쓴 스크립트를 정리한 코드라서, 세부 동작은 조금 다를 수 있습니다.
- **학습된 모델 사용:** 직접 학습하지 않아도 [Google Drive](https://drive.google.com/drive/folders/1PnYviNO-o-0jwwr7MsA3d3eTEQJJ1zs0)의 모델로 Teacher를 실행할 수 있습니다. 아래 zip 2개를 받아 풀고, 각 폴더의 경로를 넣어 주세요.
  ```bash
  # exp4-1_correction_no_dropout_ema_seed3000.zip: 평소에 움직이는 main policy
  # exp7_stalled_scene_demos_seed3000.zip: 멈추면 이어받는 recovery policy
  python sim/policy_server.py \
      --policy exp4-1_correction_no_dropout_ema_seed3000/pretrained_model \
      --recovery exp7_stalled_scene_demos_seed3000/pretrained_model
  ```
  모델마다 학습 seed가 다른 6개(3000~8000)가 있습니다. 표의 결과는 같은 seed끼리 짝지어 평가한 값입니다. 표의 baseline 모델 6개도 `baseline` 폴더에 있습니다. Student 모델은 올리지 않았습니다.
- **Policy 하나만 평가:** `policy_server.py`에서 `--recovery`를 빼면 `--policy`로 지정한 policy만 실행합니다. Baseline과 Student는 이 방법으로 평가했습니다.
- **표의 결과:** 학습 seed 3000, 5000, 7000은 배치 seed 61000에서, 4000, 6000, 8000은 62000에서 평가했습니다.
- **Student:** Teacher의 실행을 데이터로 만드는 코드는 [팀 저장소](https://github.com/ChanLumerico/aiku-hands/tree/5e7923e4cb42eb610801edd426ed50e81c81f305/sim)에 있습니다.

## 참고자료

- 시뮬레이션 환경: [LeIsaac](https://github.com/LightwheelAI/leisaac), [Isaac Lab](https://isaac-sim.github.io/IsaacLab)
- 사람 시범: [cohab-so101-pick-orange-dataset](https://huggingface.co/datasets/edge-inference/cohab-so101-pick-orange-dataset)
- Policy와 학습 코드: [ACT](https://arxiv.org/abs/2304.13705), [LeRobot](https://github.com/huggingface/lerobot) 0.7.0
- 교정 시범: [DAgger](https://arxiv.org/abs/1011.0686), [IWR](https://arxiv.org/abs/2012.06733)
- Distillation: [Policy Distillation](https://arxiv.org/abs/1511.06295)
- Vision encoder: [DINOv2](https://arxiv.org/abs/2304.07193)
