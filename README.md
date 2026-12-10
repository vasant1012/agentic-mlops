# MLflow Experiment Analysis Pipeline

This project runs a command-line pipeline that collects recent MLflow runs and
analyzes them with a local Hugging Face model. The analysis can be performed
either through a LangChain agent or directly with a Transformers model.

The pipeline uses `Qwen/Qwen2-1.5B-Instruct` by default. Model weights are
downloaded by Hugging Face when they are not already cached.

## Pipeline flow

```text
ml_logs_pipeline.py
        |
        +-- use mlflow_experiments.json if it exists
        |   `-- otherwise load the 5 newest runs from the "iris_demo" experiment
        |
        +-- choice 1: agents/mlflow_agent.py
        |   `-- LangChain ReAct agent + Hugging Face pipeline
        |
        `-- choice 2: agents/direct_analyzer.py
            |-- Direct Transformers inference
            `-- write analyzer_result.json
```

For both choices, `utils/mlflow_utils.py` is responsible for reading MLflow
run parameters and metrics and converting them to an LLM-friendly JSON object.
`utils/logger.py` writes dated log files under `logs/` and also emits messages
to the console.

## Project structure

```text
.
├── ml_logs_pipeline.py             # CLI entry point
├── mlflow_experiments.json         # Cached experiment input
├── analyzer_result.json            # Output produced by choice 2
├── requirements.txt
├── agents/
│   ├── __init__.py
│   ├── mlflow_agent.py             # Choice 1: LangChain agent
│   └── direct_analyzer.py          # Choice 2: direct Transformers analyzer
├── tools/
│   ├── __init__.py
│   └── analysis_tool.py            # Tools registered by the LangChain agent
└── utils/
    ├── __init__.py
    ├── logger.py                   # Console and rotating-file logging
    └── mlflow_utils.py             # MLflow retrieval and JSON formatting
```

## Requirements

- Python 3.10+
- An existing `mlflow_experiments.json`, or an available MLflow tracking store
  containing an experiment named `iris_demo`
- Enough disk space and memory for `Qwen/Qwen2-1.5B-Instruct`
- Internet access on the first run if the model is not present in the Hugging
  Face cache
- A CUDA-capable GPU is optional; the pipeline falls back to CPU

The default MLflow client configuration is used. In this repository, the local
`mlruns/` directory provides that configuration's tracking data when present.

## Installation

Clone the repository and enter its directory:

```bash
git clone https://github.com/vasant1012/agentic-mlops.git
cd agentic-mlops
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the pipeline from the repository root:

```bash
python ml_logs_pipeline.py
```

On startup:

1. If `mlflow_experiments.json` exists, the pipeline uses it as the analysis
   input.
2. If it does not exist, the pipeline reads up to five recent runs from the
   `iris_demo` experiment and creates `mlflow_experiments.json`.
3. The pipeline prompts for an analysis implementation:

```text
Choose implementation:
1. LangChain Agent
2. LLM Analyzer
```

### 1. LangChain Agent

This mode loads `agents.mlflow_agent.MLflowAnalysisAgent`. It initializes a
Hugging Face text-generation pipeline, registers tools from
`tools/analysis_tool.py`, and runs a LangChain `AgentExecutor`. The generated
response is printed to the terminal, along with execution time.

### 2. LLM Analyzer

This mode loads
`agents.direct_analyzer.DirectTransformerMLflowAnalyzer`. It reads the cached
JSON directly, builds an experiment-analysis prompt, runs the Qwen model, and
writes the returned string to `analyzer_result.json`. The result is also printed
to the terminal.

## Input format

`mlflow_experiments.json` is a dictionary whose keys are generated as
`run_0`, `run_1`, and so on. Each entry contains a run ID, parameters, and
metrics:

```json
{
  "run_0": {
    "run_id": "example-run-id",
    "params": {
      "C": "1.0",
      "max_iter": "200"
    },
    "metrics": {
      "accuracy": 1.0,
      "log_loss": 0.1152
    }
  }
}
```

To force the pipeline to refresh this cache from MLflow, remove
`mlflow_experiments.json` before running it.

## Runtime notes

- The model is loaded locally for each pipeline invocation.
- CPU inference can be significantly slower than CUDA inference.
- The pipeline currently targets the experiment name `iris_demo` and requests
  the five newest runs.
- Output shape is requested from the model, but is ultimately model-generated;
  consumers should validate it before using it as structured data.
