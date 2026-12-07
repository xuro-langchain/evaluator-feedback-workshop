# Evaluator feedback workshop

Online evaluators in LangSmith write feedback on your traces. This workshop takes a demo agent whose seven evaluators write feedback that is hard to use, and fixes it one bug at a time.

Everything is in one notebook, [`evaluator_feedback.ipynb`](evaluator_feedback.ipynb). The notebook is saved with its outputs from a run in RBC's LangSmith workspace, so you can read it from top to bottom without running anything, and its trace links open for members of that workspace.

The demo agent copies the shape of the `MCP-RAG-LangGraph` traces, and its seven evaluators copy the settings of the `lab:` evaluators and `rca-feedback-scorer` as they were on December 7. The demo's prompts and data are our own and synthetic.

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

## Your evaluators, before and after

The fixed evaluators are in your workspace, under the agent [Workshops](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/workshops/evaluators). Open one next to your own to compare the two configurations. We did not change your evaluators.

| Your evaluator today | Fixed copy | Bugs | What changed |
|---|---|---|---|
| [`lab:fluency`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/-/evaluators/29b01d81-561a-48b3-8870-07deee0a2971) | [`demo/fluency`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/workshops/evaluators/b44de215-e28f-4139-9f25-709506dfc945) | 1, 3, 4 | Its own key `rag_fluency` with a 1 to 5 scale and a two-line comment. Reads the last message. Scores answered conversations only |
| [`lab:coherence`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/-/evaluators/0236a929-3544-4b02-a3ed-b5390854bf52) | [`demo/coherence`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/workshops/evaluators/78dafd18-d75b-4753-8c9b-e11b425d14e0) | 1, 3, 4 | Its own key `rag_coherence`, the same comment format, the last message, answered conversations only |
| [`lab:relevance`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/-/evaluators/d113aa65-59b2-4a47-b23c-85c2d381e630) | [`demo/relevance`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/workshops/evaluators/cb5c7354-c884-4aba-a9fb-7b09a68bb044) | 1, 3, 4 | Its own key `rag_relevance`. The source is the retrieved passages, and a tree filter skips conversations whose search failed |
| [`lab:interpretation_validity (abstain=null)`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/-/evaluators/2387ab04-a89f-4ef2-a4ab-f9c50f479757) | [`demo/interpretation_validity`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/workshops/evaluators/bc916910-daaf-4c0b-9a63-b32ec70b3d55) | 2, 3, 4 | Labels `valid`, `invalid` and `not_applicable` in place of 1, 0 and null, under the key `rag_interpretation_validity` |
| [`lab:length_constraint`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/-/evaluators/3b167e4b-9bfd-46cb-b989-fea069aa0573) | [`demo/length_constraint`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/workshops/evaluators/5d2298d2-a882-480a-9161-af6042972fb3) | 3, 5 | Returns a `scores` list with a comment, and an empty list when there is no answer |
| [`lab:pattern_match`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/-/evaluators/4d1632d6-f7ee-42b6-8fd6-f46fd48b0f15) | [`demo/pattern_match`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/workshops/evaluators/a194c1a9-076a-41cd-bd2b-569d28789a98) | 3, 5 | Returns a `scores` list with a comment, and an empty list when there is no answer |
| [`rca-feedback-scorer`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/-/evaluators/a304ab7d-a6d8-4567-9ece-c35878237bc8) | [`demo/feedback_rca`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/workshops/evaluators/f20b235d-4b55-404f-8abc-515aa15e4fe9) | 6, 7 | Runs on the conversation that got the thumbs-down, and saves the diagnosis as the value of `rca` |
| none | [`demo/asked_twice`](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/workshops/evaluators/73e17c58-7776-4d22-917a-eb2b677d6ddc) | 4 | New: a thread judge that reads the whole conversation |

Running `setup.py --reset` or the notebook again replaces the `demo/` evaluators, so the links in the Fixed copy column change. The agent's evaluators page always lists the current ones.

To see the feedback that each side writes, compare the traces of [Workshops · Staging](https://smith.langchain.com/o/54b80873-d53c-45af-bb07-81a66af307d0/a/workshops/projects) with the traces of `MCP-RAG-LangGraph`.

## Run it yourself

You need Python 3.10 or later and a LangSmith API key for the workspace. The only thing to fill in is `.env`.

1. Clone [this repository](https://github.com/xuro-langchain/evaluator-feedback-workshop) and install the packages.

   ```bash
   git clone https://github.com/xuro-langchain/evaluator-feedback-workshop.git
   cd evaluator-feedback-workshop
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env`, and fill in your LangSmith API key. The workspace ID is already set to RBC's workspace.

   ```bash
   cp .env.example .env
   ```

   There is no model key to set. The judges and the code evaluator in bug 7 call Anthropic with the workspace secret `ANTHROPIC_API_KEY`, which RBC's workspace already has. There is no gateway or model provider to configure. In another workspace, add that secret under **Settings → Workspace → Secrets** first; `setup.py` stops with a message if it is missing.

3. Put the demo back to its starting state. The agent Workshops and its evaluators already exist in RBC's workspace as the workshop ends, so this replaces the `demo/` evaluators with the seven broken ones and sends twelve new conversations and two thumb votes. It changes nothing outside the agent Workshops.

   ```bash
   python setup.py --reset
   ```

   In a workspace that has never run the workshop, `python setup.py` makes everything: the agent Workshops, the seven evaluators whose names start with `demo/`, and one model configuration, `banking-rag-judge`.

4. Wait about five minutes for the evaluators to score the conversations, then open the notebook.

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

All data is synthetic. The links in the notebook's outputs point at RBC's workspace, where we last ran it on December 7, so they open only for members of that workspace. When you run the notebook yourself, it prints links to your own traces.
