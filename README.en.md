# SO-101 Pick-and-Place with Imitation Learning in Simulation

[![English](https://img.shields.io/badge/Language-English-blue)](README.en.md)
[![Korean](https://img.shields.io/badge/Language-Korean-red)](README.md)

🏆 **2nd place** at the Fall 2026 AIKU Conference

This project trains ACT policies in Isaac Sim so that an SO-101 robot arm moves three oranges onto a plate using only camera images and joint angles.
It is a Fall 2026 team project of AIKU, the deep learning society at Korea University, carried out with HandS, who are in charge of the robot hardware.

This repo covers training and evaluating the policy in simulation, and all results below were measured there. The transfer to the real robot (sim-to-real) will be carried out in a separate repository.

## Task

<img src="assets/task.en.png" width="820" alt="A policy that takes camera images and joint angles and outputs joint targets">

- **Input:** images from a front camera and a wrist camera, and 6 joint angles
- **Output:** joint targets for the next 50 steps. The robot runs 25 of them, then the policy predicts again from new images. One step is 1/60 s.
- **Success:** within 30 seconds, all three oranges must be on the plate with the gripper more than 10 cm away from them, held for 1 second. The oranges start at random positions every time.

Training starts from [100 public human demonstrations](https://huggingface.co/datasets/edge-inference/cohab-so101-pick-orange-dataset), recorded by teleoperating the robot in simulation.

## Results

| Baseline | Teacher | Student |
|:---:|:---:|:---:|
| <img src="assets/baseline.gif" width="240" alt="The baseline misses an orange and stalls"> | <img src="assets/teacher.gif" width="240" alt="The recovery policy takes over after a stall"> | <img src="assets/student.gif" width="240" alt="The student moves all three oranges"> |
| Misses an orange and stalls until time runs out | Stalls, then a second policy takes over and succeeds | Succeeds on the same layout as the baseline |

| Policy | Success rate | Successes / trials | 95% CI |
|---|:---:|:---:|:---:|
| **Baseline:** ACT trained on human demonstrations only | 62.0% | 186 / 300 | 56–67% |
| **Teacher:** switches between two policies | **94.3%** | 283 / 300 | 91–96% |
| **Student:** a single policy | **93.0%** | 93 / 100 | 86–97% |

The Teacher also succeeded 480 times (96.0%) on 500 new layouts that were not used to choose the configuration.

The table below adds one change at a time. The third column counts how many of the 900 oranges were picked up on the first attempt.

| Step | Added | Picked up on first attempt | Successes / trials | Success rate |
|:---:|---|:---:|:---:|:---:|
| - | Baseline | 621 / 900 | 186 / 300 | 62.0% |
| 1 | Correction segments, front-camera augmentation | 737 / 900 | 231 / 300 | 77.0% |
| 2 | Training without dropout | 804 / 900 | 259 / 300 | 86.3% |
| 3 | Recovery policy takes over after a stall | 798 / 900 | 262 / 300 | 87.3% |
| 3 | Better stall detection, release when stalled while holding | 818 / 900 | 267 / 300 | 89.0% |
| 3 | Placing on a free spot of the plate | 830 / 900 | 274 / 300 | 91.3% |
| 3 | Weight EMA for the main policy | 858 / 900 | 283 / 300 | 94.3% |
| 4 | Distillation into a single Student | - | 93 / 100 | 93.0% |

- **Evaluation:** From the baseline to Step 3, policies from 6 training seeds were each run on 50 layouts (100 distinct layouts in total). The Student was trained with 1 seed and run on the same 100 layouts.
- **Same-layout comparison:** Out of 300 trials, only the Teacher succeeded in 108 and only the baseline in 11 (McNemar test, p < 0.001).
- **Repeated measurement:** The simulator gives slightly different results even under identical conditions. A second evaluation of the Teacher on the same layouts gave 276 / 300 (92.0%). The rows of Step 3 differ by only 3–9 successes, so the effect of each one alone is uncertain.

<details>
<summary><b>Vision encoder comparison</b></summary>
<br>

We replaced ResNet18, the vision encoder of ACT, with DINOv2. For each encoder, two policies trained on human demonstrations only, without dropout, were evaluated on the same 50 layouts. DINOv2 did not give better results, so we kept ResNet18. The code is in [a teammate's repository](https://github.com/Heineeee/aiku-hands/tree/ad795e1f910ce614932843fd3ee34ad98f4eb086/src/aiku_hands/policies/act_vit).

| Vision encoder | Successes / trials |
|---|:---:|
| **ResNet18 (used)** | **69 / 100** |
| DINOv2 ViT-S/14, fine-tuned | 61 / 100 |
| DINOv2 ViT-S/14, frozen | 48 / 100 |

</details>

## Key Challenges

- **Small errors cause misses:** When the same arm motion is replayed with the orange shifted, it still lifts the orange 88% of the time at 1 cm, but only 12% at 3 cm.
- **One miss leads to a stall:** The human demonstrations contain almost no recovery from mistakes, so the policy does not go back for an orange it has missed. Of the baseline's 114 failures, 69 (61%) ended with the arm stalled until time ran out.
- **Performance varies between training runs:** With identical settings, the number of successes out of 50 ranges from 23 to 36 depending on the seed. A small evaluation cannot tell an improvement from chance.

## Approach

We first analyzed the failures, then **reduced misses (Steps 1 and 2), made the robot recover from the remaining ones (Step 3), and merged everything into one policy (Step 4)**.

<img src="assets/method.en.png" width="820" alt="The four steps of the pipeline">

### Step 1. Collect corrections at the moment of failure

The baseline runs in simulation, and when it makes a mistake a script briefly takes over and corrects it. The corrected segment is added to the training data. As in DAgger, the correct actions are collected in the states the policy actually reaches.

<img src="assets/correction.gif" width="480" alt="Moving over the orange just before the gripper closes">

*A correction that moves over the orange just before the gripper closes (6x slow motion)*

- **262 correction segments:** 149 align the gripper before closing, 94 pick up a missed orange again, and 19 place an orange well inside the plate. The scripts use the orange coordinates from the simulator, but the policy never receives them.
- **190 segments of the policy's own motion:** Parts of the same runs that the policy did well are also used for training. Runs that failed in the end are left out.
- **Sampling ratio:** The corrections are few and short, so they are sampled to fill half of every epoch.
- **Augmentation:** The front camera is placed slightly differently every time, so only the front images are randomly shifted and rotated during training.

### Step 2. Train without dropout

ACT is trained with dropout 0.1, which is turned off at inference. This mismatch made the policy predict positions different from those it had learned.

- **Symptom:** When picking up the farthest orange first, the gripper always closed off to the same side (median 13.8 mm).
- **Finding the cause:** Turning dropout back on in the trained policy and averaging several predictions brought the offset to 0.0 mm.
- **Fix:** We retrained with dropout 0. The offset dropped to 0.6 mm, and misses larger than 20 mm went from 110 to 8.

### Step 3. A recovery policy takes over after a stall

For the misses that remain, a separate recovery policy is trained only on recovering from stalls. The two policies together with the rules below form the Teacher.

<img src="assets/recovery.gif" width="480" alt="A demonstration that picks up an orange from a stalled pose and places it on the plate">

*A demonstration for the recovery policy: starting from a stalled pose, it places one orange on the plate (2x slow motion)*

- **Recovery policy:** We recreated scenes in which a policy had stalled and collected 197 segments where a script moves one orange using grasps from the human demonstrations. Training mixes these segments and the human demonstrations half and half.
- **Stall detection:** The recovery policy takes over when the gripper stays in one place without holding anything, or the arm stays folded. After moving one orange, control returns to the main policy.
- **Placing rules:** If the arm stalls while holding an orange, the gripper opens. If another orange is already at the target position, the arm places the orange on a free spot of the plate instead.
- **Weight EMA:** The main policy uses an exponential moving average (EMA) of its weights during training.

Stall detection and the rules also use only camera images, joint angles, and past commands.

### Step 4. Distill the Teacher into one policy

The Teacher needs two policies and several rules, which makes it complicated to run on a real robot. We turn its behavior into data and train a single policy on it.

- **Data:** The Teacher ran on 500 new layouts. With the stalled time cut out, this gave 516 motion segments.
- **Training:** These segments are added to the Step 1 data at a ratio of 1/3, and one ACT is trained from scratch with the same settings as the main policy.

For the code, see [`sim/collect.py`](sim/collect.py) and [`sim/experts/`](sim/experts) (corrections), [`sampling.py`](pick_orange/sampling.py) (sampling ratio), [`teacher.py`](pick_orange/teacher.py) and [`placing.py`](pick_orange/placing.py) (switching and rules of Step 3), and [`configs/`](configs) (training settings).

## Contributions & Limitations

**Contributions**

- I analyzed the baseline's failures, and designed and implemented Steps 1–3: collecting corrections, the training method, and the policy switching with its rules. The success rate on the same layouts rose from 62.0% to 94.3%.
- My AIKU teammates built the baseline and the evaluation environment, and carried out the distillation of Step 4 and the vision encoder comparison. HandS built and repaired the real robot. The team repository is [ChanLumerico/aiku-hands](https://github.com/ChanLumerico/aiku-hands).

**Limitations**

- **Real robot:** On the real robot, we have only confirmed that motions from simulation can be replayed. The success rate there was not measured.
- **Remaining failures:** In 12 of the Teacher's 17 failures, an orange bounced to a place the arm cannot reach.

## Usage

Training and simulation use separate Python environments. Training one policy takes about 1 hour on an RTX 4090, or about 2 hours 20 minutes on an RTX 5060 Ti 16GB.

- **Training:** Python 3.12, `pip install -r requirements.txt`
- **Simulation:** [LeIsaac](https://github.com/LightwheelAI/leisaac) 0.4.0 (Isaac Sim 5.1, Isaac Lab 2.3)

```bash
# Human demonstrations
hf download edge-inference/cohab-so101-pick-orange-dataset --repo-type dataset --local-dir data/cohab_orange
# Corrections: download the 6 zip files from the link below and unzip them into data/ (4.8 GB)

# Training (training environment)
python scripts/train.py configs/baseline.yaml --seed 3000
python scripts/train.py configs/main.yaml --seed 3000
python scripts/train.py configs/recovery.yaml --seed 3000

# Run the Teacher (training environment, keep it running for the next command)
python sim/policy_server.py \
    --policy runs/main_s3000/checkpoints/040000/pretrained_model_ema \
    --recovery runs/recovery_s3000/checkpoints/040000/pretrained_model

# Evaluate on 50 layouts (simulation environment, add --video_dir to save videos)
python sim/evaluate.py --episodes 50 --seed 61000 --out results/teacher.jsonl

# Success rate with its confidence interval, and the comparison with the baseline on the same layouts
python scripts/summarize.py results/teacher.jsonl --baseline results/baseline.jsonl
```

- **Corrections:** Available on [Google Drive](https://drive.google.com/drive/folders/1Yem5BZfYdOxKQprF07LOt2BMDU9yuZtl). To collect your own, use [`collect.py`](sim/collect.py) and [`build_dataset.py`](scripts/build_dataset.py). They are cleaned-up versions of the scripts that produced the released data, so small details may differ.
- **Using the trained models:** You can run the Teacher without training, using the models on [Google Drive](https://drive.google.com/drive/folders/1PnYviNO-o-0jwwr7MsA3d3eTEQJJ1zs0). Download and unzip the two files below, then pass the path of each folder.
  ```bash
  # exp4-1_correction_no_dropout_ema_seed3000.zip: main policy, moves the arm by default
  # exp7_stalled_scene_demos_seed3000.zip: recovery policy, takes over when the arm stalls
  python sim/policy_server.py \
      --policy exp4-1_correction_no_dropout_ema_seed3000/pretrained_model \
      --recovery exp7_stalled_scene_demos_seed3000/pretrained_model
  ```
  Each model comes in 6 training seeds (3000–8000). The results in the table pair the two policies with the same seed. The 6 baseline models from the table are in the `baseline` folder. The Student is not included.
- **Evaluating a single policy:** Without `--recovery`, `policy_server.py` runs only the policy given by `--policy`. The baseline and the Student were evaluated this way.
- **Reported results:** Training seeds 3000, 5000, and 7000 were evaluated with layout seed 61000, and 4000, 6000, and 8000 with 62000.
- **Student:** The code that turns the Teacher's runs into data is in the [team repository](https://github.com/ChanLumerico/aiku-hands/tree/5e7923e4cb42eb610801edd426ed50e81c81f305/sim).

## References

- Simulation environment: [LeIsaac](https://github.com/LightwheelAI/leisaac), [Isaac Lab](https://isaac-sim.github.io/IsaacLab)
- Human demonstrations: [cohab-so101-pick-orange-dataset](https://huggingface.co/datasets/edge-inference/cohab-so101-pick-orange-dataset)
- Policy and training code: [ACT](https://arxiv.org/abs/2304.13705), [LeRobot](https://github.com/huggingface/lerobot) 0.7.0
- Corrections: [DAgger](https://arxiv.org/abs/1011.0686), [IWR](https://arxiv.org/abs/2012.06733)
- Distillation: [Policy Distillation](https://arxiv.org/abs/1511.06295)
- Vision encoder: [DINOv2](https://arxiv.org/abs/2304.07193)
