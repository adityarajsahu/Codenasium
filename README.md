# Codenasium
RL training gym for coding LLMs

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[train,dev]'
sudo bash scripts/setup_host.sh          # Docker and gVisor
env -u PYTHONPATH .venv/bin/pytest       # PYTHONPATH cleared so system (e.g. ROS) plugins are not loaded
```
