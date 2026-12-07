# Evaluator feedback workshop

Online evaluators in LangSmith write feedback on your traces. This workshop takes a demo agent whose seven evaluators write feedback that is hard to use, and fixes it one bug at a time.

Everything is in one notebook, [`evaluator_feedback.ipynb`](evaluator_feedback.ipynb). The notebook is saved with its outputs, so you can read it from top to bottom without running anything.

## The seven bugs

| Bug | Fix |
|---|---|
| 1. Multiple evaluators share the same feedback key | Give each evaluator its own key, and a comment with two labelled lines |
| 2. One feedback key mixes two scales | Use labels where the answer is a category |
| 3. Evaluators attempt to run on invalid traces | Filter on the conversation, and add a tree filter when the score depends on a step inside it |
| 4. Judges are given the wrong text | Point each placeholder at the right part of the trace. Use a thread judge to read a whole conversation |
| 5. Code evaluators return a score with no reason, and crash on an empty answer | Return a `scores` list with a comment, or an empty list |
| 6. User feedback arrives as a separate trace | A collector turns the thumb vote span into feedback on the conversation |
| 7. The diagnosis of a thumbs-down is hidden inside a comment | Run on conversations with a thumbs-down, and save the label as the value |

Each section has four parts: the bug, why it happens, a few traces that show it, and the fix running on new traces. Each fix is made in code, and a screenshot shows the same settings in the LangSmith UI.

## Run it yourself

You need Python 3.10 or later, a LangSmith workspace where you can create evaluators, and an Anthropic API key.

1. Clone [this repository](https://github.com/xuro-langchain/evaluator-feedback-workshop) and install the packages.

   ```bash
   git clone https://github.com/xuro-langchain/evaluator-feedback-workshop.git
   cd evaluator-feedback-workshop
   pip install -r requirements.txt
   ```

2. Set your LangSmith API key. If the key can reach more than one workspace, set the workspace too.

   ```bash
   export LANGSMITH_API_KEY="<your key>"
   export LANGSMITH_WORKSPACE_ID="<your workspace ID>"   # Only when the key reaches several workspaces.
   ```

3. In LangSmith, open **Settings → Workspace → Secrets** and add a secret named `ANTHROPIC_API_KEY` that holds your Anthropic API key. The judges and the code evaluator in bug 7 use this secret. Your code never reads it.

4. Set up the demo agent. This makes one agent, `banking-rag-assistant`, with seven evaluators whose names start with `demo/`, saves one model configuration, `banking-rag-judge`, and sends twelve conversations and two thumb votes. It changes nothing else in the workspace.

   ```bash
   python setup.py
   ```

5. Wait about five minutes for the evaluators to score the conversations, then open the notebook.

   ```bash
   jupyter lab evaluator_feedback.ipynb
   ```

The notebook waits for feedback after each fix, so a full run takes about 45 minutes.

## The other commands

| Command | What it does |
|---|---|
| `python setup.py --check` | Says whether the workshop is ready to start. It changes nothing |
| `python setup.py --reset` | Puts the seven evaluators back as the workshop starts, and sends the conversations again |
| `python setup.py --finished` | Puts the evaluators as the workshop ends |
| `python setup.py --remove` | Removes the evaluators and the model configuration. The agent and its traces stay |
| `python check_feedback.py "<your project>"` | Checks the feedback in one of your own projects. It only reads |

## What is in this folder

| File | What it is |
|---|---|
| `evaluator_feedback.ipynb` | The workshop |
| `rag_assistant.py` | The demo agent. Its replies are written in advance, so no model runs and the evaluators find the same faults each time |
| `setup.py` | Makes the agent and its evaluators |
| `check_feedback.py` | Reads a project's feedback and points at the same seven bugs |
| `starting/`, `finished/` | The code evaluators as the workshop starts and ends |
| `collector/` | The OpenTelemetry collector configuration and the feedback translator from bug 6 |
| `images/` | Screenshots of the evaluators in the LangSmith UI |

All data is synthetic. The links in the notebook's outputs point at the workspace where it was last run, so they open only for members of that workspace. Run the notebook to get links to your own traces.
