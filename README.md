# AgentsCourt

The official implementation of the paper titled [AgentsCourt: Building Judicial Decision-Making Agents with Court Debate Simulation and Legal Knowledge Augmentation (EMNLP 2024 Findings)](https://arxiv.org/abs/2403.02959). 

![Overview of our multi-agent framework for Judicial Decision-Making](https://github.com/Hezhitao2021/SimuCourt/blob/main/Framework.png)

## Judge result processing

`AgentsCourt/judge_result_process.py` reads `SimuCourt1.18(2).json` and
`case_refine.json` from the current working directory. Install `openai` and
`tqdm`, and set `OPENAI_API_KEY` in your environment before running the script.
The default endpoint is `https://api.openai.com/v1`; `OPENAI_BASE_URL` configures
an alternative OpenAI-compatible endpoint.

Model responses are parsed as JSON, with a Python literal fallback for legacy
outputs. Judgment results must be dictionaries of strings, and legal citations
must be lists of strings. Invalid responses follow the existing per-case error
handling and are excluded from the output.

Run the offline regression tests (no API key or third-party packages required):

```sh
python3 -m unittest discover -s tests -v
```


