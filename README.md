# drone-llm-placement

Code and inputs of a simulation study of a building-inspection drone: where a language model helps in the control
loop, where it costs more than it gives, and where the reading of an operator message should run.

It accompanies the paper *Where Does a Large Language Model Belong on a Resource-Constrained Inspection Drone?
A Communication-Aware Placement Study*.

A drone flies over a 10 x 10 grid of cells of one building on a limited battery, captures one image per cell,
and decides for each image whether to send it now, store it, compress it or drop it. Images are real images of the
BFD-UAV2K dataset; two detectors (a small one on the drone, a larger one at the backend) are trained on the
training split, and the simulator replays their stored scores. The score is timely recall: the priority-weighted
share of defect cells the backend detects, where an image that arrives more than 120 s after its capture counts
half.

The study has three parts.

1. **Classical controllers.** Relay, Greedy, the Planner and two oracles on seven scenarios (link good, normal,
   poor or absent; low battery; two small-buffer scenarios), a base-station distance sweep at deadlines of 60, 120
   and 300 s, building leave-out, untuned planner weights (1, 1), and an image-decision delay sweep.
2. **A language model in the loop.** A model that picks every action (the LLM controller), and a per-image adviser
   that picks how one image is handled: waiting (the drone hovers for the answer) or non-waiting, on every image or
   only on images with P(defect) >= 0.1 (gated). Controls charge the planner the same wait, the same energy or the
   same delay; a fixed rule replaces the gated adviser by "store at the knee level".
3. **Operator messages.** 36 development and 72 test messages written by people. A keyword parser reads them; a
   language model is the backup reader when the parser is unsure. The main grid measures what a reading is worth
   in a mission; the placement grid compares the model on the drone, the model at the base station and asking the
   operator. The predictions and their pass criteria are in [PREDICTIONS.md](PREDICTIONS.md).

## Layout

| folder | content |
|---|---|
| `sim/` | simulator: resources, link model, environment, scoring, the message environment |
| `controllers/` | Relay, Greedy, Planner, oracles, LLM controller, per-image adviser, keyword parser, reading prompt |
| `configs/` | `default.yaml` (the normal scenario), `scenarios/`, fitted tables, manifests of the run groups |
| `data/messages/` | the development and test messages with their keys (anonymous writer IDs) |
| `data/scores/image_scores.csv` | per-image scores of both detectors on the validation and test images (no pixels) |
| `data/split/buildings.csv` | the split by building |
| `scripts/` | data, detectors, flights, tables |
| `docs/prompts.md` | every prompt sent to a model |
| `slurm/example.sbatch` | one generic batch job |

Every script writes below `results/` (set `RESULTS_DIR` to move it). A flight whose record exists is skipped, so a
stopped job is started again with the same command.

## Install

Two conda environments, one for the simulator and the detectors and one for the model server:

```bash
conda env create -f environment_sim.yml      # environment "sim"
conda env create -f environment_llm.yml      # environment "llm" (vLLM 0.32.0)
conda activate sim
```

The simulator, the classical flights, the message flights and the tables need a CPU only. The model server needs
one GPU with 16 GB or more (32 GB for Granite 8B at the settings used here).

## Data

BFD-UAV2K, Hugging Face dataset `RealUAV-SD/UAV2K`, revision `f735a95bc524cea2dae9a8318708ede925c14829`, release
`BFD-UAV2K-exact-dedup-r1`: 2,000 images of 42 buildings, split by building into 1,600 training, 200 validation and
200 test images. The dataset is not part of this release.

```bash
python scripts/data_download.py --dry-run         # resolve the pinned revision, download nothing
python scripts/data_download.py                   # download (7.0 GB), check SHA-256, extract to data/bfd_uav2k/
python scripts/data_split.py --check              # the split by building: 1600/200/200 images, 42 buildings
python scripts/data_split.py --exact-duplicates   # compare the folder with data/split/buildings.csv, look for identical images
python scripts/data_near_duplicates.py --workers 8   # near-duplicate search across the splits
```

## Detectors: use the score file, or train

The simulator needs only `data/scores/image_scores.csv`: image id, split, building, label, classes, the onboard
detector's score and calibrated P(defect), and for each of the five compression levels (original, near_lossless,
knee, lossy, minimal) the backend score and the file size in MB. A backend detection is a score at or above the
threshold in `configs/tables/backend_threshold.yaml`: the highest threshold with validation recall of at least 0.95.

```bash
python scripts/score_metrics.py --expect     # backend recall 0.845 (87 of 103), 5 false alarms of 97, AUROC 0.966; onboard AUROC 0.904
python scripts/backend_threshold.py --check  # the threshold rule on the validation scores
python scripts/fit_tables.py --check         # recall table, compression curve and size constants against configs/
```

To rebuild the score file from the images (two GPUs, about 12 hours):

```bash
python scripts/detectors_train.py --devices 0,1   # configs/detectors.yaml: YOLOv8 backend and onboard models, 60 epochs
python scripts/detectors_eval.py --device 0       # mAP and AUROC on the test split
python scripts/compression_ladder.py --device 0   # both detectors at every compression level
python scripts/calibrate_onboard.py --device 0    # configs/tables/onboard_calibration.yaml
python scripts/build_score_file.py                # data/scores/image_scores.csv
python scripts/backend_threshold.py               # configs/tables/backend_threshold.yaml
python scripts/fit_tables.py                      # configs/tables/recall_table.yaml, compression_curve.yaml
```

## Flights

Seeds 0-29 are the main seeds and seeds 200-229 the second, fresh set; development and tuning use seeds 100-129
with validation images (`dataset.pool: val`).

### Classical controllers

`configs/manifests/classical.tsv` lists the run groups: set, scenario, controller, variant, config overrides.

```bash
python scripts/run_classical.py --list
python scripts/run_classical.py --set link --seeds 0-29,200-229        # good, normal, poor, none
python scripts/run_classical.py --set stress --seeds 0-29,200-229      # low_battery, poor_tight, none_tight
python scripts/run_classical.py --set distance --seeds 0-29,200-229    # distance sweep, deadlines 60, 120, 300 s
python scripts/run_classical.py --set leaveout --seeds 0-29,200-229    # one test building left out
# the same four sets with the suffix _k11 fly the untuned weights (1, 1): --set link_k11, ...
```

One mission takes about half a second on one core.

### Language model in the loop

`configs/manifests/llm.tsv` lists the run groups (`python scripts/make_llm_manifest.py` writes it). Every flight
charges the model's fixed single-stream latency (`configs/llm_latency.yaml`), sends one request at a time, and uses
an answer cache that starts empty.

```bash
# groups without a model: the planner controls and the image-decision delay sweep
python scripts/run_llm.py --set control latency --seeds 0-29 --without-model --workers 8
# per-image adviser (waiting, non-waiting, gated), one model per server
bash scripts/start_llm_server.sh g2b -- python scripts/run_llm.py --set handling --variant 'g2b_*' --seeds 0-29
bash scripts/start_llm_server.sh l3b -- python scripts/run_llm.py --set handling --variant 'l3b_*' --seeds 0-29
bash scripts/start_llm_server.sh g8b -- python scripts/run_llm.py --set handling --variant 'g8b_*' --seeds 0-29
# LLM controller
bash scripts/start_llm_server.sh g2b -- python scripts/run_llm.py --set controller --variant 'g2b_*' --seeds 0-29
bash scripts/start_llm_server.sh g8b -- python scripts/run_llm.py --set controller --variant 'g8b_*' --seeds 0-29
# which configurations are flown again on seeds 200-229 (prints the commands), and the fixed knee rule
python scripts/llm_decide.py
# repeatability: the gated non-waiting Granite 2B adviser a second time on an empty answer cache
bash scripts/start_llm_server.sh g2b -- python scripts/run_llm.py --set repeat --seeds 0-29
# adviser robustness: the planner, the waiting control and the waiting Granite 2B adviser with the untuned weights (1, 1)
# (set k11) and without building B14 (set without_B14)
python scripts/run_llm.py --set k11 without_B14 --seeds 0-29 --without-model --workers 8
bash scripts/start_llm_server.sh g2b -- python scripts/run_llm.py --set k11 without_B14 --variant g2b_blocking --seeds 0-29
# single-stream latency per model (the GPU held alone)
bash scripts/start_llm_server.sh g2b -- python scripts/llm_latency.py bank
bash scripts/start_llm_server.sh g2b -- python scripts/llm_latency.py measure
python scripts/llm_latency.py summary
```

The classical flights of the sets `link` and `stress` must exist before `llm_decide.py` and before the tables.

### Operator messages

```bash
python scripts/messages_dev.py keyword                                   # the keyword parser on the 36 development messages
bash scripts/start_llm_server.sh g2b -- python scripts/messages_read.py test --model g2b   # three readings of the 72 test messages
bash scripts/start_llm_server.sh l3b -- python scripts/messages_read.py test --model l3b
bash scripts/start_llm_server.sh g8b -- python scripts/messages_read.py test --model g8b
python scripts/messages_flights.py readings --set test                   # every system's reading of every message
python scripts/messages_flights.py tasks                                 # number of flight tasks (one task = 360 flights)
python scripts/messages_flights.py fly --task 0                          # one task; run them all, for example as an array job
python scripts/messages_flights.py missing                               # tasks that are not complete
python scripts/messages_report.py                                        # results/messages/REPORT.md and tables/
```

`messages_read.py dev` and `messages_dev.py llm` give the same readings and scores for the development messages.

Writers A1 to A3 wrote the development messages; writers B1, B2, B3, C1, C2 and C3 wrote the test messages and
are the writers W1 to W6 of the paper's supplement, in that order.

Models read at temperature 0, but a reading is not guaranteed to repeat across runs or library versions: a rerun
can change a single reading of a model without changing its counts.

## Tables and figures

Every command writes to `results/tables/` (the message study to `results/messages/tables/`).

| output | command | content |
|---|---|---|
| `detector_metrics.csv` | `python scripts/tables.py detector_metrics` | detector metrics on validation and test, from the score file |
| `compression_ladder.csv` | `python scripts/tables.py compression_ladder` | backend recall and file size per compression level |
| `link_levels.csv` | `python scripts/tables.py link_levels` | base-station distance and rate maps of the link levels |
| `classical_sweep.csv` | `python scripts/tables.py classical_sweep` | timely and eventual recall and coverage per scenario and controller |
| `relay_vs_planners.csv` | `python scripts/tables.py relay_vs_planners` | Greedy, Planner and oracles minus Relay and minus Greedy (Table II: Planner minus Relay, tuned weights, all 60 seeds) |
| `building_sensitivity.csv` | `python scripts/tables.py building_sensitivity` | building leave-out |
| `distance_sweep.csv` | `python scripts/tables.py distance_sweep` | distance sweep at deadlines of 60, 120 and 300 s |
| `fig_distance_sweep.pdf` | `python scripts/tables.py fig_distance_sweep` | timely recall against base-station distance |
| `latency_breakeven.csv` | `python scripts/tables.py latency_breakeven` | image-decision delay sweep |
| `fig_latency_breakeven.pdf` | `python scripts/tables.py fig_latency_breakeven` | loss in timely recall against the decision delay |
| `llm_latency_single_stream.csv` | `python scripts/tables.py llm_latency_single_stream` | single-stream latency per model and prompt |
| `handling_results.csv` | `python scripts/tables.py handling_results` | per-image adviser against the Planner |
| `handling_hover_choice_split.csv` | `python scripts/tables.py handling_hover_choice_split` | waiting, energy-only and delayed-planner controls |
| `handling_confirmation.csv` | `python scripts/tables.py handling_confirmation` | configurations ahead on seeds 0-29, flown again on seeds 200-229 |
| `handling_repeatability.csv` | `python scripts/tables.py handling_repeatability` | the gated non-waiting adviser flown twice |
| `handling_knee_rule.csv` | `python scripts/tables.py handling_knee_rule` | the fixed knee rule against the gated adviser and the Planner |
| `handling_robustness.csv` | `python scripts/tables.py handling_robustness` | the waiting Granite 2B adviser with all buildings, without building B14 and with the untuned weights (1, 1): hover part, adviser minus Planner, choice part |
| `full_controller.csv` | `python scripts/tables.py full_controller` | LLM controller against Planner, Greedy and Relay |
| all of the above | `python scripts/tables.py all` | writes every table the records allow |
| `readings_summary.csv`, `readings.csv` | `python scripts/messages_report.py` | readings of the test messages: correct, harmful, unsure, other; McNemar |
| `missions.csv`, `placement_contrasts.csv` | `python scripts/messages_report.py` | main grid and placement grid: metrics, paired differences, both intervals |
| `verdicts.csv` | `python scripts/messages_report.py` | the eight predictions of PREDICTIONS.md |

Where the tables and figures of the paper come from:

| paper | output |
|---|---|
| Table I | `link_levels.csv`, `compression_ladder.csv` |
| Table II | `classical_sweep.csv`, `relay_vs_planners.csv` |
| Fig. 2(a) | `distance_sweep.csv`, `fig_distance_sweep.pdf` |
| Fig. 2(b) | `latency_breakeven.csv`, `fig_latency_breakeven.pdf` |
| Fig. 2(c) | `missions.csv` (main grid, low battery, information on) |
| Table III | `full_controller.csv`, `handling_results.csv`, `handling_hover_choice_split.csv` |
| Table IV | `verdicts.csv` |
| Tables V to VII | `readings_summary.csv`, `readings.csv` |
| Table VIII | `missions.csv` (main grid) |
| Table IX | `missions.csv` (placement grid), `placement_contrasts.csv` |
| adviser robustness table of the supplement | `handling_robustness.csv` |

Paired differences carry a mean, the half-width of the 95% Student t interval, a p value, and a Holm decision
within the table and seed set. The message study adds the bootstrap clustered by message.

## Models

| key | Hugging Face repository | revision |
|---|---|---|
| `g2b` | `ibm-granite/granite-3.1-2b-instruct` | `bbc2aed595bd38bd770263dc3ab831db9794441d` |
| `l3b` | `meta-llama/Llama-3.2-3B-Instruct` | `0cb88a4f764b7a12671c53f0838cd831a0843b95` |
| `g8b` | `ibm-granite/granite-3.1-8b-instruct` | `4009206d5fc95d2e65a7b7633e159d6e97e25d35` |

Served with vLLM 0.32.0: `--dtype float16 --max-model-len 8192 --gpu-memory-utilization 0.75`, one model per GPU,
one request at a time, temperature 0, JSON-schema guided decoding. `scripts/start_llm_server.sh` pins the
revisions. The detectors are Ultralytics YOLOv8 models trained by `scripts/detectors_train.py`.

## Hardware and run times

The study runs on a cluster with 32 GB NVIDIA Tesla V100 GPUs and CPU nodes; times are rough.

| step | resources | time |
|---|---|---|
| detector training and every measurement | 2 GPUs, 16 cores | about 12 h |
| classical flights, all sets, 60 seeds | CPU, 357 groups | about 30 s per group and core |
| planner controls and delay sweep | CPU | minutes |
| per-image adviser, one model, one scenario, 30 seeds | 1 GPU | 0.5 to 3 h |
| LLM controller, one model, one scenario, 30 seeds | 1 GPU | 3 to 6 h |
| readings of the 72 test messages, three runs | 1 GPU | about 5 min per model |
| message flights, 432,000 | CPU, 1,200 tasks | about 6 min per task and core |
| tables and the message report | CPU, 16 cores | minutes |

## Licence

Code: Apache License 2.0, see [LICENSE](LICENSE).

The operator messages in `data/messages` and the score file in `data/scores` are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The BFD-UAV2K images and the language models are not part of this repository and keep their own licences.
