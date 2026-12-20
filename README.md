# Wayfinder

Wayfinder generates one follow-up question about trains, taxis, hotels, restaurants or attractions. It accepts English and French. It has no booking service, live travel data or conversation history.

## Demo

From the project folder run `python app.py` and open [the local app](http://127.0.0.1:5050). Restart any older server first. Select all three models, choose the English train example and generate. Then try the French restaurant. Compare which missing detail each model asks about. Upload accepts one UTF-8 text file of up to 2,000 characters. Elapsed time includes the first model load.

- [Experiment notebook](docs/Wayfinder.ipynb) reads saved results by default. Set REBUILD only for a fresh GPU training run.
- [Report](results/Wayfinder.html) uses the two PNG charts beside it. Keep the results directory together.
- [Presentation](page://page_17e0c7b62dc481918d0bac963b23675b) covers the same experiment.
- [Assignment](docs/NLP_Final_Project.pdf) specifies Option 2, common requirements and the interactive application bonus.

## Five source files

| Command or source | Purpose |
| --- | --- |
| `python data.py` | Rebuild data/travel.json from data/multi3woz.zip. |
| `models.py` | Define the networks, load the tokenizer and generate replies. |
| `python train.py` | Replace the tokenizer and all three best checkpoints. Optional argument small trains GRU and Scratch together. Argument mt0 trains only mT0. |
| `python -X utf8 evaluate.py` | Generate test replies and charts. Use --plots to redraw charts from existing logs. |
| `python -X utf8 app.py --check` | Verify the form, input validation, causal mask and all three live endpoints against direct inference. |

The report and presentation describe this run. Review and update their analysis after any retraining. The earlier projects in archive are historical snapshots. Active code has no dependency on them.

## Reproduction

Use Python 3.13 and the dependencies in requirements.txt. On this computer runtime/gpu_lib contains CUDA PyTorch and runtime/packages contains SentencePiece. On another machine install a CUDA build of PyTorch compatible with the GPU, then run `python -m pip install -r requirements.txt`. Training requires CUDA. Saved checkpoints also support CPU inference. For a portable training workflow use the notebook with a GPU runtime. The browser interface uses templates/index.html.

Keep weights/mt0 with the trained MT0.pt file. Only the last two decoder blocks are stored in that checkpoint. The notebook contains download instructions for the base model and the data archive. The raw Multi3WOZ zip for this run has SHA-256 `da238995eed56ed76551c19d0d3fc58e039b62197514ca0d7b705880664ca65e`. Random seed 7 controls initialization and shuffling. Different GPUs or library versions can change numerical results.

## Submission audit

| Requirement | Evidence or remaining work |
| --- | --- |
| §1 and §2 | One project, Option 2. Confirm the actual 4–5 members and record each member’s implementation, experimentation, evaluation and writing. |
| §3 Option 2 | English and French single-turn generation, attention GRU, custom PyTorch encoder-decoder and Hugging Face mT0. Both languages have meaningful examples and errors. The manual Transformer code is an AI-assisted reference. Student implementation and understanding are still required. |
| §4.1–4.3 | Report sections 2–4, data.py, domain chart, normalization, ID separation, tokenizers, unknown tokens and padding. |
| §4.4 | Two learning rates per architecture, AdamW, dropout, gradient clipping, early stopping, best checkpoints, training and validation curves. |
| §4.5–4.6 | Test outputs and metrics in results, training times and parameter counts, strengths, errors and ten qualitative comparisons in the report. |
| §5.1 | Local app with typed input, upload, selection, side-by-side output, latency and feedback. §5.2 is optional and omitted. §5.3 applies to Option 1. |
| §6 | Notebook, slides, report sections 1–9 and demo instructions. The team must present and demonstrate the live app. |
| §7.1 | Implementation, experiments, reproducibility, presentation and report evidence above. Individual discussion is graded in person. No grade is assumed. |

The shared competition and its paper format belong to Option 3. Verify the live demo and each member’s explanation before submission. No student names or contributions have been invented.

## Attribution

Hu et al. (2023), [Multi3WOZ paper](https://aclanthology.org/2023.tacl-1.79/) and [data archive](https://github.com/cambridgeltl/multi3woz). [BigScience mT0-small](https://huggingface.co/bigscience/mt0-small). Cho et al. (2014) and Vaswani et al. (2017). PyTorch, Hugging Face Transformers, SentencePiece, Flask, Matplotlib and Jupyter. OpenAI Codex assisted with data selection, implementation, GPU experiments, evaluation, writing and design. Keep this disclosure and add the team’s actual work.
