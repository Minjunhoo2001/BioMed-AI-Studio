# Reproducibility and release procedure

Use a separate Python 3.11 environment. Install Ollama and compatible PyTorch as described in the README. Review the inherited requirements before installing on another OS. The local environment inventory and `pip check` produced by the notebook are descriptive, not a portable lockfile. `pip check` does not prove a clean install works. Run `python -m pytest -q` in a new environment and run `python make_demo_data.py` then `python launch_studio.py --data-dir demo_data`; stop with Ctrl+C. Test all nine pages, real import and extraction on a disposable library; check errors and safe abstention. No public binding or public hosting.

## Prepare a GitHub portfolio (manual)

Use the notebook-generated source-only directory named `BioMed-AI-Studio-portfolio`. It contains the unchanged RC8.1 application, evaluation code, synthetic tests and documentation, not private data or generated reports. Inspect it before publishing. No license is selected for you; review the authorship and third-party licenses and select your own license if authorized. Do not upload private source or research data. Check the staged files:

```bash
git init
git add --all
git status --short
git diff --cached --stat
git diff --cached --name-only
```

After review, configure your Git identity if necessary and commit locally: `git commit -m "Prepare BioMed AI Studio release candidate"`. Create a new empty private GitHub repository (recommended initially), then set the real remote URL yourself and push the branch after inspection. Tag a candidate, e.g. `v1.0.0-rc8.1`, only after checking the commit; do not tag stable v1.0.0 until gates pass. Public visibility is a separate decision. Do not place credentials in notebooks or commands stored in the project. No GitHub upload is performed by this workflow.
