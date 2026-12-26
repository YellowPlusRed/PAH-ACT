# PAH-ACT | Review materials

The source overlay contains the PAH-ACT implementation, the ACT and diffusion policy modules used for comparison, and the RoboMME Gymnasium adapter.

## Source map

- `src/lerobot/policies/pah_act/modeling_pah_act.py` implements temporal pooling, the history GRU, transition prediction, belief update, progress loss, signature supervision, decoding and state reset. See `configuration_pah_act.py` for defaults. The simulation trainers set task-specific overrides.
- `simulation/history.py` adds one causal history token to ACT. This baseline has neither stage labels nor a carried belief.
- `outputs/counting_transfer_v1` implements SwingXtimes. `outputs/pick_mirror_v1` implements PickXtimes. The task scripts define sampling, demonstration trajectories, observation timing and training batches.
- `simulation/seeds.json` and `layouts.json` fix the 50 evaluation scenes for each task. The evaluators check layout equality and reset the policy before each episode. The archived evaluation entry points are consolidated here to cover all four training seeds and only the reported evaluation range. The small import module `simulation/train.py` and `run.sh` provide portable paths.

## Environment

Use Linux, Bash, CUDA with bfloat16 support, and a Vulkan renderer. Start with a separate editable checkout of Hugging Face LeRobot 0.4.4 and install the ACT and diffusion dependencies in both Python environments. Copy the overlay into that checkout. The scripts directly import the policy classes. No factory registration is required. The LeRobot modules retain their upstream license in LICENSE-LeRobot.txt.

Use RoboMME/robomme_benchmark at commit `6a4cc42ecc94623d593ee00ed087bfe5a0e90434`, its matching ManiSkill-robomme fork, dependencies and assets in the simulator environment. The working installation used PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, einops 0.8.2, diffusers 0.35.2, transformers 4.57.6 and safetensors 0.7.0. The training environment used NumPy 2.2.6. The simulator used NumPy 1.26.4 and SAPIEN 3.0.3. The simulation environment also loads weights for evaluation. Keep the order of the two camera streams unchanged.

## Running the simulation protocol

Run from the archive root, replacing the example absolute paths. Use a fresh LeRobot checkout for the overlay. Prepare each task's demonstrations once. The example below trains and evaluates the full model for one seed.

```bash
export LEROBOT=/path/to/lerobot
export ROBOMME=/path/to/robomme_benchmark
export MANISKILL=/path/to/ManiSkill-robomme
export TRAIN=/path/to/training/bin/python
export SIM=/path/to/simulator/bin/python
cp -R src/lerobot/. "$LEROBOT/src/lerobot/"
bash run.sh demo SwingXtimes
bash run.sh train SwingXtimes 1000 full
bash run.sh eval SwingXtimes 1000 full
```

The same commands accept PickXtimes. Use seeds 1000, 1001, 1002 and 1003 for both tasks. The eight method keys are shown below. Each trainer saves final weights after 4,000 updates with batch size 16. The two ACT-family scripts set the chunk length and number of executed actions to ten. DP executes ten actions from a sampled sequence.

| Key | Comparison | Entry point / setting |
|---|---|---|
| act | ACT | jitter.py, ACTPolicy |
| history | ACT+History | fit.py, HistoryPolicy |
| dp | Diffusion Policy | fit.py, DecisionDP in eval_other.py |
| full | PAH-ACT | jitter.py, ordered initialization and recursive prior |
| uniform | Uniform initialization | Recursive prior and trainable matrix initialized with equal probabilities |
| frozen | Frozen transitions | Recursive prior and ordered transition logits held fixed throughout training |
| norecur | PAH-ACT without recursion | progress_use_recursive_prior=False |
| noaction | PAH-ACT without action history | history_action_scale=0 |

Each run has its own directory under `simulation/<task>/<training seed>/<method>/`. The evaluators skip completed JSON files under `x5/`. For a rollout, success is the Boolean field `success`. Completion is `completed` divided by nine for Swing or seven for Pick. Include failures and timeouts in both averages. For the first lift, count trials with at least one confirmed event. For three cycles, require at least seven events for Swing or six for Pick. Use terminal success for the final column. Model-predicted stages are separate from the simulator event list.

## Physical policy

PAH-ACT is built on LeRobot and can use its standard workflow for real-robot training and deployment.
