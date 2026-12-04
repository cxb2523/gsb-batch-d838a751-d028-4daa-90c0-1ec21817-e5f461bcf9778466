"""Tests for RawNetworkInterfaceDriver.setup_netns teardown handling.

These tests use fake forwarding scripts (real short-lived subprocesses started
through the normal subprocess.Popen path) and a fake namespace agent backed by
local socketpairs, so no real network interface or privileged unshare() is
required.
"""

import contextlib
import os
import socket
import subprocess
import sys

import pytest

from labgrid.binding import BindingState
from labgrid.driver import RawNetworkInterfaceDriver
from labgrid.driver.exception import ExecutionError
from labgrid.driver.rawnetworkinterfacedriver import _terminate_forward
from labgrid.resource.remote import RemoteNetworkInterface
from labgrid.util.netns import DefaultNetNamespace, NetNamespace

# A forwarder which just sleeps until it is terminated. It keeps the pipes open
# so it behaves like the real ns-macvtap/labgrid-tap-fwd processes.
FORWARDER_SCRIPT = r"""
import sys
import time

while True:
    time.sleep(3600)
"""

# A forwarder which exits immediately with a fixed exit code, simulating a
# forwarding process dying during setup.
DYING_FORWARDER_SCRIPT = r"""
import sys

sys.exit(7)
"""


class FakeNSAgent:
    """Stand-in for the agent running inside a (remote or local) netns."""

    # Class-level so tests can toggle macvtap visibility with monkeypatch.
    macvtap_present = True

    def __init__(self, host=None):
        self.host = host
        self.pid = os.getpid()
        self.socket_table = {}
        self._next_id = 1
        self._tun_fds = []

    # context manager protocol used by AgentWrapper
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for fd in self._tun_fds:
            with contextlib.suppress(OSError):
                os.close(fd)
        for sock in self.socket_table.values():
            with contextlib.suppress(OSError):
                sock.close()
        return False

    def load(self, name):
        assert name == "netns"
        return self

    def unshare(self):
        return None

    def get_pid(self):
        return self.pid

    def get_prefix(self):
        return [sys.executable]

    def get_intf(self):
        return "tap0"

    def get_links(self):
        links = [{"ifname": "lo", "ifindex": 1, "address": "00:00:00:00:00:00"}]
        if self.host is not None:
            if self.macvtap_present:
                links.append({"ifname": "macvtap0", "ifindex": 2, "address": "be:df:8f:7a:12:db"})
        else:
            links.append({"ifname": "tap0", "ifindex": 3, "address": "be:df:8f:7a:12:db"})
        return links

    def create_tun(self, address=None):
        # A pipe stands in for the tap device. Like the real agent it returns
        # a raw integer fd that the driver wraps with os.fdopen(); the agent
        # keeps its own end for cleanup.
        read_fd, write_fd = os.pipe()
        self._tun_fds.extend((read_fd, write_fd))
        return ("", read_fd)

    def create_socket(self, *args, **kwargs):
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        sockid = self._next_id
        self._next_id += 1
        self.socket_table[sockid] = a
        # The caller receives a raw integer fd, like the real agent passes.
        return ({"id": sockid}, b.detach())

    def socket_close(self, sockid):
        sock = self.socket_table.pop(sockid, None)
        if sock is not None:
            sock.close()

    def socket_call(self, sockid, func, args, kwargs):
        return (0, None)

    def socket_dup(self, sockid):
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        sockid = self._next_id
        self._next_id += 1
        self.socket_table[sockid] = a
        return ({"id": sockid}, b)

    def list_sockets(self):
        return list(self.socket_table.keys())

    def getaddrinfo(self, *args, **kwargs):
        return (0, [])


class FakeAgentWrapper:
    """AgentWrapper replacement dispatching to FakeNSAgent instances."""

    def __init__(self, host=None):
        self.agent = FakeNSAgent(host)

    def __enter__(self):
        return self.agent.__enter__()

    def __exit__(self, *exc):
        return self.agent.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self.agent, name)


class RecordingPopen(subprocess.Popen):
    """Popen subclass remembering every forwarding process that was started."""

    instances = []

    def __init__(self, *args, **kwargs):
        if os.name == "nt":
            # Windows' subprocess does not support pass_fds at all. The fake
            # forwarding scripts never use the tap fd, so dropping it locally
            # exercises the same teardown logic; the fd is still wrapped by
            # tun_file and closed through the ExitStack. On Linux pass_fds is
            # passed through unchanged.
            kwargs.pop("pass_fds", None)
        super().__init__(*args, **kwargs)
        RecordingPopen.instances.append(self)


@pytest.fixture
def forwarder_script(tmp_path):
    script = tmp_path / "forwarder.py"
    script.write_text(FORWARDER_SCRIPT)
    return script


@pytest.fixture
def dying_forwarder_script(tmp_path):
    script = tmp_path / "dying_forwarder.py"
    script.write_text(DYING_FORWARDER_SCRIPT)
    return script


@pytest.fixture
def driver(target, mocker, forwarder_script):
    iface = RemoteNetworkInterface(target, None, host="fake-host", ifname="eth0")
    drv = RawNetworkInterfaceDriver(target, "rawnet", manage_interface=False)

    # The driver is bound automatically on construction. Mark it active
    # without running on_activate(), which would invoke the real "ip" command
    # through the process wrapper; these tests only exercise setup_netns.

    drv.state = BindingState.active

    mocker.patch("labgrid.driver.rawnetworkinterfacedriver.AgentWrapper", FakeAgentWrapper)
    mocker.patch("labgrid.driver.rawnetworkinterfacedriver.subprocess.Popen", RecordingPopen)
    RecordingPopen.instances.clear()

    # Replace the remote ssh/sudo command wrapping with a direct invocation of
    # the local fake forwarding script.
    iface.wrap_command = lambda cmd: [sys.executable, str(forwarder_script)]
    return drv


def _no_tentative_addresses(self, ns):
    return False


def _assert_terminated(proc):
    """Assert the process was terminated and reaped.

    On POSIX a signal-terminated process reports a negative return code, while
    Windows reports the positive TerminateProcess exit code (1). Either way the
    process is no longer alive, which is what teardown must guarantee.
    """
    assert proc.poll() is not None
    if os.name == "nt":
        assert proc.returncode == 1
    else:
        assert proc.returncode < 0  # terminated by a signal


def test_setup_netns_normal_exit_cleans_up_everything(driver, mocker):
    mocker.patch.object(RawNetworkInterfaceDriver, "_has_tentative_address", _no_tentative_addresses)

    with driver.setup_netns() as ns:
        assert isinstance(ns, NetNamespace)
        # Exercise socket creation inside the namespace.
        with ns.socket(socket.AF_UNIX, socket.SOCK_DGRAM):
            pass
        processes = list(RecordingPopen.instances)
        assert len(processes) == 2
        for proc in processes:
            assert proc.poll() is None  # still running while the namespace is active

    # Both forwarding processes were terminated and reaped (no zombies).
    for proc in processes:
        _assert_terminated(proc)
        # The parent no longer holds any of their pipes open.
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                assert stream.closed


def test_setup_netns_timeout_tears_down(driver, mocker):
    # Keep addresses tentative forever so the IPv6 negotiation wait reaches
    # its (mocked, immediately expired) timeout instead of completing.
    mocker.patch.object(RawNetworkInterfaceDriver, "_has_tentative_address", lambda self, ns: True)
    mocker.patch(
        "labgrid.driver.rawnetworkinterfacedriver.Timeout",
        lambda timeout: type("ExpiredTimeout", (), {"expired": True})(),
    )

    with pytest.raises(TimeoutError, match="IPv6 address negotiation"), driver.setup_netns():
        pass

    for proc in RecordingPopen.instances:
        _assert_terminated(proc)


def test_setup_netns_macvtap_timeout_tears_down(driver, mocker, monkeypatch):
    # Hide the macvtap interface so the wait loops until the (mocked,
    # immediately expired) timeout.
    monkeypatch.setattr(FakeNSAgent, "macvtap_present", False)
    mocker.patch(
        "labgrid.driver.rawnetworkinterfacedriver.Timeout",
        lambda timeout: type("ExpiredTimeout", (), {"expired": True})(),
    )

    with pytest.raises(TimeoutError, match="remote macvtap"), driver.setup_netns():
        pass

    # Only the remote forwarder existed at this point, and it must be gone.
    assert len(RecordingPopen.instances) == 1
    _assert_terminated(RecordingPopen.instances[0])


def test_remote_forwarder_dying_raises_execution_error_with_exit_code(driver, dying_forwarder_script, monkeypatch):
    iface = driver.iface
    # Hide the macvtap interface so the wait loop keeps polling and notices
    # the forwarder exiting rather than succeeding immediately.
    monkeypatch.setattr(FakeNSAgent, "macvtap_present", False)

    def dying_wrap(cmd):
        return [sys.executable, str(dying_forwarder_script)]

    iface.wrap_command = dying_wrap

    with pytest.raises(ExecutionError) as exc_info, driver.setup_netns():
        pass

    assert "exit code 7" in exc_info.value.msg
    # The dead process was still reaped.
    proc = RecordingPopen.instances[0]
    assert proc.poll() == 7


def _dying_script_path(tmp_path):
    script = tmp_path / "dying_local_forwarder.py"
    script.write_text(DYING_FORWARDER_SCRIPT)
    return script


def test_local_forwarder_dying_raises_execution_error_with_exit_code(driver, mocker, monkeypatch, tmp_path):
    mocker.patch.object(RawNetworkInterfaceDriver, "_has_tentative_address", lambda self, ns: True)

    # The local forwarder command is built from the namespace prefix, so make
    # the fake agent's prefix point at the dying script.
    dying_script = _dying_script_path(tmp_path)

    def dying_prefix(self):
        return [sys.executable, str(dying_script)]

    monkeypatch.setattr(FakeNSAgent, "get_prefix", dying_prefix)

    with pytest.raises(ExecutionError) as exc_info, driver.setup_netns():
        pass

    assert "Local tap forward" in exc_info.value.msg
    assert "exit code 7" in exc_info.value.msg

    for proc in RecordingPopen.instances:
        assert proc.poll() is not None


def test_setup_netns_caller_exception_tears_down(driver, mocker):
    mocker.patch.object(RawNetworkInterfaceDriver, "_has_tentative_address", _no_tentative_addresses)

    with pytest.raises(RuntimeError, match="boom"), driver.setup_netns():
        raise RuntimeError("boom")

    for proc in RecordingPopen.instances:
        _assert_terminated(proc)


def test_setup_netns_releases_namespace_sockets_on_teardown(driver, mocker):
    mocker.patch.object(RawNetworkInterfaceDriver, "_has_tentative_address", _no_tentative_addresses)

    local_agent = None

    original_init = FakeAgentWrapper.__init__

    def capturing_init(self, host=None):
        original_init(self, host)
        nonlocal local_agent
        if host is None:
            local_agent = self.agent

    mocker.patch.object(FakeAgentWrapper, "__init__", capturing_init)

    with driver.setup_netns() as ns:
        sock = ns.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        # Intentionally do not close sock here; teardown must release it.
        assert local_agent.list_sockets()

    assert local_agent.list_sockets() == []
    # The local mirror FD can still be closed by the caller afterwards.
    sock.close()


def test_terminate_forward_handles_already_dead_process(forwarder_script):
    proc = subprocess.Popen(
        [sys.executable, str(forwarder_script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    proc.kill()
    proc.wait()
    # Must neither raise nor leave a zombie behind.
    _terminate_forward(proc)
    assert proc.poll() is not None


def test_terminate_forward_handles_none():
    _terminate_forward(None)


def test_default_branch_starts_no_processes(target, mocker):
    from labgrid.resource.base import NetworkInterface

    NetworkInterface(target, None, ifname="eth0")
    drv = RawNetworkInterfaceDriver(target, "rawnet", manage_interface=False)
    drv.state = BindingState.active

    popen = mocker.patch("labgrid.driver.rawnetworkinterfacedriver.subprocess.Popen")
    agent_wrapper = mocker.patch("labgrid.driver.rawnetworkinterfacedriver.AgentWrapper")

    with drv.setup_netns() as ns:
        assert isinstance(ns, DefaultNetNamespace)
        assert ns.intf == "eth0"

    popen.assert_not_called()
    agent_wrapper.assert_not_called()
