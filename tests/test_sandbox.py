"""These need Docker, gVisor and the pinned Python image; they are skipped without Docker."""

import dataclasses
import json
import subprocess
import uuid

import pytest

from rlsandbox.sandbox import DockerSandbox, Limits, SandboxError, Toolbox, sweep
from rlsandbox.sandbox import docker as sandbox_docker
from rlsandbox.tasks import toy
from rlsandbox.tasks.schema import DEFAULT_IMAGE


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True)


try:
    reachable = docker("version").returncode == 0
except OSError:
    reachable = False
pytestmark = pytest.mark.skipif(not reachable, reason="Docker is not reachable")


@pytest.fixture(scope="module")
def box():
    with DockerSandbox({"a.txt": "hello\n"}) as sandbox:
        yield sandbox


def test_runs_under_gvisor_without_privileges(box):
    assert docker("inspect", box.name, "--format", "{{.HostConfig.Runtime}}").stdout.strip() == "runsc"
    output = box.run("uname -r; id -u; grep CapEff /proc/self/status").output.split()
    assert "gvisor" in output[0] and output[1] == "1000" and int(output[-1], 16) == 0


def test_has_no_network(box):
    code = "import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)"
    result = box.run(f'python3 -c "{code}"')
    assert result.exit_code != 0 and "unreachable" in result.output.lower()


def test_only_workspace_and_tmp_are_writable(box):
    assert box.run("touch /etc/x").exit_code != 0
    assert box.run("touch /usr/x").exit_code != 0
    assert box.run("touch x /tmp/x").exit_code == 0


def test_host_environment_is_not_passed_in(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-token-value")
    with DockerSandbox() as sandbox:
        assert "secret-token-value" not in sandbox.run("env").output


def test_disk_is_capped(box):
    result = box.run("dd if=/dev/zero of=big bs=1M count=64; stat -c %s big; rm big")
    assert int(result.output.split()[-1]) <= box.limits.workspace_mb * 1024 * 1024


def test_timeout_kills_the_command_but_not_the_sandbox(box):
    limits_result = box.run("sleep 30 & sleep 30", timeout=2)
    assert limits_result.timed_out and not limits_result.sandbox_died
    assert box.run("echo ok").output.strip() == "ok"


def test_endless_output_is_truncated(box):
    result = box.run("yes", timeout=2)
    assert result.truncated and len(result.output) < box.limits.output_bytes + 200


def test_fork_bomb_is_contained():
    with DockerSandbox() as sandbox:
        bomb = "import os,time\nwhile True:\n    if os.fork()==0:\n        time.sleep(3); os._exit(0)\n"
        sandbox.write("bomb.py", bomb)
        result = sandbox.run("python3 bomb.py")
        assert result.exit_code != 0 and not result.sandbox_died
        assert "Resource temporarily unavailable" in result.output


def test_memory_hog_gets_memory_error(box):
    result = box.run('python3 -c "x = bytearray(1 << 30)"')
    assert "MemoryError" in result.output and not result.sandbox_died


def test_limits_cannot_be_raised(box):
    assert box.run("ulimit -u 4096").exit_code != 0


def test_stopping_the_inner_timeout_hits_the_host_deadline():
    with DockerSandbox() as sandbox:
        result = sandbox.run("kill -STOP $PPID; sleep 60", timeout=2)
        assert result.timed_out and result.sandbox_died
        assert sandbox.run("echo ok").sandbox_died


def test_a_dead_sandbox_is_a_result_not_an_exception():
    with DockerSandbox() as sandbox:
        docker("kill", sandbox.name)
        assert sandbox.run("echo ok").sandbox_died


def test_exceeding_the_sandbox_memory_cap_is_a_result():
    # Each process stays under its own limit; together they exceed the container's.
    hog = "import time; b = b'x' * (300 << 20); time.sleep(5)"
    with DockerSandbox({"hog.py": hog}) as sandbox:
        assert sandbox.run("for i in 1 2 3; do python3 hog.py & done; wait").sandbox_died
        assert sandbox.run("echo ok").sandbox_died


def test_background_processes_neither_hang_nor_outlive_a_command():
    with DockerSandbox() as sandbox:
        result = sandbox.run("sleep 77 & setsid sleep 77 & echo hi")
        assert result.output.strip() == "hi" and not result.timed_out
        assert "77" not in sandbox.run("cat /proc/[0-9]*/cmdline | tr '\\0' ' '").output
        sandbox.run("kill -9 -1")
        assert not sandbox.run("echo ok").sandbox_died


def test_failed_start_and_dead_owners_leave_nothing_behind(monkeypatch):
    real = sandbox_docker._docker

    def slow_run(*args, **kwargs):
        result = real(*args, **kwargs)
        if args[0] == "run":
            raise SandboxError("docker run timed out")
        return result

    monkeypatch.setattr(sandbox_docker, "_docker", slow_run)
    failed = DockerSandbox()
    with pytest.raises(SandboxError):
        failed.__enter__()
    monkeypatch.undo()
    assert docker("inspect", failed.name).returncode != 0

    name = f"rlsandbox-orphan-{uuid.uuid4().hex[:8]}"
    docker("run", "-d", "--name", name, "--runtime=runsc", "--network=none", "--label", "rlsandbox",
           "--label", "rlsandbox.owner=999999999", DEFAULT_IMAGE, "sleep", "60")
    sweep()
    assert docker("inspect", name).returncode != 0


def test_missing_runtime_fails_closed():
    with pytest.raises(SandboxError):
        with DockerSandbox(runtime="no-such-runtime"):
            pass


def test_containers_are_removed():
    with DockerSandbox() as sandbox:
        name = sandbox.name
        assert sweep() == 0  # the owner is alive
    assert docker("ps", "-a", "-q", "--filter", f"name={name}").stdout.strip() == ""


def test_export_skips_links_and_ignores_shadow_modules():
    with DockerSandbox({"pkg/m.py": "x = 1\r\n", "json.py": "raise SystemExit('shadowed')"}) as sandbox:
        sandbox.run("ln -s /etc/passwd link")
        assert sandbox.export() == {"pkg/m.py": "x = 1\r\n", "json.py": "raise SystemExit('shadowed')"}
        with pytest.raises(ValueError):
            sandbox.export(max_files=1)


def test_bad_tool_calls_are_results(box):
    tools = Toolbox(box)
    bad = [
        ("delete", {}), (None, {}), ("read_file", None), ("read_file", {}),
        ("read_file", {"path": "../etc/passwd"}), ("read_file", {"path": "/etc/passwd"}),
        ("read_file", {"path": "\udcff"}), ("run_command", {"command": "a\0b"}),
        ("run_command", {"command": "x" * 10_000}), ("run_command", {"command": 3}),
    ]
    for name, arguments in bad:
        assert tools.call(name, arguments).invalid, (name, arguments)
    assert not tools.call("read_file", {"path": "missing"}).invalid  # a failed call, not a malformed one
    assert len(tools.log) == len(bad) + 1
    json.dumps(tools.log)


def test_toy_task_end_to_end_through_the_tools():
    task = next(t for t in toy.generate() if t.metadata["kind"] == "fix")
    with DockerSandbox(task.files, image=task.image) as sandbox:
        tools = Toolbox(sandbox)
        assert tools.call("list_files", {}).output.split() == ["solution.py", "test_solution.py"]
        assert tools.call("run_command", {"command": "python3 test_solution.py"}).exit_code != 0
        tools.call("write_file", {"path": "solution.py", "content": task.reference["solution.py"]})
        assert tools.call("run_command", {"command": "python3 test_solution.py"}).output.strip() == "ok"
        assert tools.call("submit", {}).exit_code == 0 and tools.submitted
        assert tools.call("list_files", {}).invalid


def test_concurrent_sandboxes_do_not_share_files():
    limits = dataclasses.replace(Limits(), workspace_mb=8)
    with DockerSandbox(limits=limits) as one, DockerSandbox(limits=limits) as two:
        one.write("secret", "1")
        assert two.read("secret").exit_code != 0
