# Codenasium
RL training gym for coding LLMs

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[train,dev]'
sudo bash scripts/setup_host.sh          # Docker and gVisor
env -u PYTHONPATH .venv/bin/pytest       # PYTHONPATH cleared so system (e.g. ROS) plugins are not loaded
```

## Training and measuring

```bash
python -m rlsandbox.tasks.build && python -m rlsandbox.reward.validate      # prepare the tasks
python -m rlsandbox.train.grpo --mix toy=352 --steps 40 --out runs/my-run    # add --resume to continue
python -m rlsandbox.eval.evaluate --seed 2 --adapter runs/my-run/checkpoint-40 --out runs/my-run-val
python -m rlsandbox.eval.compare runs/baseline-val-0 runs/my-run-val
```

How each part works and what it measured is in `docs/`.
