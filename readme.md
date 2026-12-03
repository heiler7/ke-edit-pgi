# MULTI-HOP KNOWLEDGE EDITING THROUGH IN-PARAMETER GRAPH INJECTION FOR LARGE LANGUAGE MODELS

This repository contains the code of our method **EditPGI**, which is built on EasyEdit with LoRA.

<p align="center">
  <img src="figs/overallarch2.png" alt="Overall architecture of EditPGI" width="90%">
</p>

## Repository Structure

```
ke-edit-pgi/
├── easyeditor/                # Core library
│   ├── editors/               # Main editing pipeline (editor.py)
│   ├── models/                # Implementations of editing methods (LoRA, MEMIT, ROME, ...)
│   ├── dataset/               # Dataset loaders (MQuAKE, KnowEdit, ...)
│   ├── evaluate/              # Evaluation utilities
│   ├── trainer/               # Training utilities
│   └── util/                  # Misc helpers
├── examples/                  # Entry scripts
│   ├── run_knowedit_llama2.py # Main script for MQuAKE knowledge editing
│   └── data/                  # MQuAKE benchmark and processed data files
├── hparams/                   # Hyperparameter configs for each editing method
│   └── LoRA/                  # LoRA configs 
├── steer/                     # Steering-related modules
├── figs/                      # Figures
├── tutorial-notebooks/        # Tutorial notebooks
├── requirements.txt
└── readme.md
```

### 1. Environment Setup

```shell
cd ke-edit-pgi
conda create -n editpgi python=3.10.3
conda activate editpgi
pip install -r requirements.txt
```



### 2. Benchmark

MQuAKE Benchmark (cite in our paper)



### 3. Knowledge Editing

```shell
cd examples
python run_knowedit_llama2.py     --editing_method=LoRA     --hparams_dir=../hparams/LoRA/llama-7b      --data_dir=./data/data/mquake_easyedit_3k_1_add_alias.json     --datatype='mquake' 

# 1 edited, 100 edited and all edited settings are adjusted through the variable '_sequential_edit' in file 'EasyEdit/examples/run_knowedit_llama2.py' and the variable 'chunk_size' in file 'EasyEdit/easyeditor/editors/editor.py':
```

|                  | 1 edited | 100 edited | all edited    |
| ---------------- | -------- | ---------- | ------------- |
| _sequential_edit | False    | True       | True          |
| chunk_size       | None     | 100        | len(requests) |

### 4. Hyperparameters

Due to the page limit, the full hyperparameter settings are provided here (referenced in our response to reviewers).

**Adapter (DoRA) and optimization settings.** EditPGI injects trainable adapters into the `q_proj` and `v_proj` modules of all attention layers, with DoRA enabled by default (`use_dora=True`, `use_rslora=False`).

| Hyperparameter | LLaMA-2-7B | Vicuna-7B |
| -------------- | ---------- | --------- |
| rank           | 128        | 128       |
| lora_alpha     | 128        | 256       |
| lora_dropout   | 0          | 0         |
| learning rate (Stage 1) | 6e-5 | 6e-5  |
| learning rate (Stage 2) | 3.6e-5 (0.6x) | 3.6e-5 (0.6x) |
| training steps (per stage) | 10 | 15 |
| batch size     | 2          | 2         |
| weight decay   | 0          | 0         |
| max sequence length | 30   | 30        |
| optimizer      | Adam       | Adam      |

Stage 2 uses a learning rate scaled by 0.6 relative to Stage 1 (`lr_stage2 = lr * 0.6` in `lora_editpgi_main9.py`).

**Graph expansion settings** (defaults in `easyeditor/models/lora/data_engine9_template.py`):

| Hyperparameter | Value | Description |
| -------------- | ----- | ----------- |
| num_paths      | 5     | number of diverse KG paths sampled per edit |
| max_depth      | 4     | max hops per sampled path |
| max_degree     | 15    | max neighbors considered per node during sampling |
| max_relevant_paths | 3 | paths retained for context construction |
| context QA per triple  | 1 | generated context memorization samples per triple |
| reasoning QA per path  | 1 | generated CoT reasoning samples per path |
| max augmented samples  | 25 | upper bound of augmented samples per edit |
| gen_max_length | 1000  | max token length of generated context |
| random seed    | 42    | seed for path sampling |

### 5. Two-Stage Training Details

Each edit is expanded into four task types, trained sequentially in two stages:

| Stage | Task types | Objective |
| ----- | ---------- | --------- |
| Stage 1 | Context Memorization, Subgraph Summarization | KL divergence (vs. one-hot targets) for Subgraph Summarization, cross-entropy for Context Memorization |
| Stage 2 | Standard Edit, Reasoning QA | cross-entropy, prompt tokens masked with `-100` |

Duplicate (prompt, target_new) pairs are removed before each stage. The two stages run serially on the same adapter, without re-initialization between stages.