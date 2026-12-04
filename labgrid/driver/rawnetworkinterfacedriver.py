# pylint: disable=no-member
import contextlib
import json
import logging
import os
import shlex
import subprocess
import time

import attr

from ..factory import target_factory
from ..resource.common import NetworkResource
from ..resource.remote import RemoteNetworkInterface
from ..step import step
from ..util.agentwrapper import AgentWrapper
from ..util.helper import processwrapper
from ..util.managedfile import ManagedFile
from ..util.netns import DefaultNetNamespace, NetNamespace
from ..util.timeout import Timeout
from .common import Driver
from .exception import ExecutionError


def _terminate_forward(proc):
    """Terminate a tap forward process and reap it, closing its pipes.

    This is safe to call from an ExitStack callback on every teardown path:
    a process which has already exited is only reaped, and all operations are
    idempotent so nothing leaks even when the caller's pipes were closed
    earlier.
    """
    if proc is None:
        return

    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    # Close any pipes the parent still holds. Closing a pipe more than once,
    # or after the child has exited, is harmless.
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()


@target_factory.reg_driver
@attr.s(eq=False)
class RawNetworkInterfaceDriver(Driver):
    """RawNetworkInterface - Manage a network interface and interact with it at a low level

    Args:
        manage_interface (bool, default=True): if True this driver will
        setup/teardown the interface on activate/deactivate. Set this to False
        if you are managing the interface externally.
    """

    bindings = {
        "iface": {"NetworkInterface", "RemoteNetworkInterface", "USBNetworkInterface"},
    }
    manage_interface = attr.ib(default=True, validator=attr.validators.instance_of(bool))

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        self._record_handle = None
        self._replay_handle = None

    def on_activate(self):
        if self.manage_interface:
            self._set_interface("up")
            self._wait_state("up")

    def on_deactivate(self):
        if self.manage_interface:
            self._set_interface("down")
            self._wait_state("down")

    def _wrap_command(self, args):
        def _wrap(args, extra_arg=None):
            cmd = ["sudo", "labgrid-raw-interface"]
            if extra_arg is not None:
                cmd.append(extra_arg)
            cmd += args
            return self.iface.wrap_command(cmd)

        if self.logger.isEnabledFor(logging.DEBUG):
            try:
                original_call = subprocess.check_output(
                    _wrap(args, "--dry-run"), text=True, stderr=subprocess.DEVNULL
                ).rstrip()
                host = getattr(self.iface, "host", "localhost")
                self.logger.debug("running '%s' on %s via labgrid-raw-interface", original_call, host)
            except subprocess.CalledProcessError:
                # not all sub commands support dry run
                pass

        return _wrap(args)

    @step(args=["state"])
    def _set_interface(self, state):
        """Set interface to given state."""
        cmd = ["ip", self.iface.ifname, state]
        cmd = self._wrap_command(cmd)
        processwrapper.check_output(cmd, loglevel=logging.DEBUG)

    @Driver.check_active
    def set_interface_up(self):
        """Set bound interface up."""
        self._set_interface("up")

    @Driver.check_active
    def set_interface_down(self):
        """Set bound interface down."""
        self._set_interface("down")

    def _get_state(self):
        """Returns the bound interface's operstate."""
        if_state = self.iface.extra.get("state")
        if if_state:
            return if_state

        cmd = ["cat", f"/sys/class/net/{self.iface.ifname}/operstate"]
        output = processwrapper.check_wrapped_output(self.iface, cmd, loglevel=logging.DEBUG).decode("ascii")
        if_state = output.strip()
        return if_state

    @Driver.check_active
    def get_state(self):
        """Returns the bound interface's operstate."""
        return self._get_state()

    @step(title="wait_state", args=["expected_state", "timeout"])
    def _wait_state(self, expected_state, timeout=60):
        """Wait until the expected state is reached or the timeout expires."""
        timeout = Timeout(float(timeout))

        while True:
            if self._get_state() == expected_state:
                return
            if timeout.expired:
                raise TimeoutError(
                    f"exported interface {self.iface.ifname} did not go {expected_state} within {timeout.timeout} seconds"
                )
            time.sleep(1)

    @Driver.check_active
    def wait_state(self, expected_state, timeout=60):
        """Wait until the expected state is reached or the timeout expires."""
        self._wait_state(expected_state, timeout=timeout)

    @Driver.check_active
    def get_ethtool_settings(self):
        """
        Returns settings via ethtool of the bound network interface resource.
        """
        cmd = ["ethtool", "--json", self.iface.ifname]
        # ignore netlink error: Operation not permitted, relevant info is still emitted
        output = processwrapper.check_wrapped_output(self.iface, cmd, stderr=None, loglevel=logging.DEBUG).decode(
            "utf-8"
        )
        return json.loads(output)[0]

    @Driver.check_active
    @step(args=["settings"])
    def ethtool_configure(self, **settings):
        """
        Change settings on interface.

        Supported settings are described in ethtool(8) --change (use "_" instead of "-").
        """
        cmd = ["ethtool", "change", self.iface.ifname]
        cmd += [item.replace("_", "-") for pair in settings.items() for item in pair]
        cmd = self._wrap_command(cmd)
        processwrapper.check_output(cmd, loglevel=logging.DEBUG)

    @Driver.check_active
    def get_ethtool_eee_settings(self):
        """
        Returns Energy-Efficient Ethernet settings via ethtool of the bound network interface
        resource.
        """
        cmd = ["ethtool", "--json", "--show-eee", self.iface.ifname]
        output = processwrapper.check_wrapped_output(self.iface, cmd, stderr=None, loglevel=logging.DEBUG).decode(
            "utf-8"
        )
        return json.loads(output)[0]

    @Driver.check_active
    @step(args=["settings"])
    def ethtool_configure_eee(self, **settings):
        """
        Change Energy-Efficient Ethernet settings via ethtool of the bound network interface
        resource.

        Supported settings are described in ethtool(8) --set-eee (use "_" instead of "-").
        """
        cmd = ["ethtool", "set-eee", self.iface.ifname]
        cmd += [item.replace("_", "-") for pair in settings.items() for item in pair]
        cmd = self._wrap_command(cmd)
        processwrapper.check_output(cmd, loglevel=logging.DEBUG)

    @Driver.check_active
    def get_ethtool_pause_settings(self):
        """
        Returns pause parameters via ethtool of the bound network interface resource.
        """
        cmd = ["ethtool", "--json", "--show-pause", self.iface.ifname]
        output = processwrapper.check_wrapped_output(self.iface, cmd, stderr=None, loglevel=logging.DEBUG).decode(
            "utf-8"
        )
        return json.loads(output)[0]

    @Driver.check_active
    @step(args=["settings"])
    def ethtool_configure_pause(self, **settings):
        """
        Change pause parameters via ethtool of the bound network interface resource.

        Supported settings are described in ethtool(8) --pause
        """
        cmd = ["ethtool", "pause", self.iface.ifname]
        cmd += [item for pair in settings.items() for item in pair]
        cmd = self._wrap_command(cmd)
        processwrapper.check_output(cmd, loglevel=logging.DEBUG)

    def _stop(self, proc, *, timeout=None):
        assert proc is not None

        try:
            _, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            _, err = proc.communicate()
            raise

        if proc.returncode:
            raise subprocess.CalledProcessError(
                returncode=proc.returncode,
                cmd=proc.args,
                stderr=err,
            )

    @Driver.check_active
    @step(args=["filename", "count", "timeout"])
    def start_record(self, filename, *, count=None, timeout=None):
        """
        Starts tcpdump on bound network interface resource.

        Args:
            filename (str): name of a file to record to, or None to record to stdout
            count (int): optional, exit after receiving this many number of packets
            timeout (int): optional, number of seconds to capture packets before tcpdump exits
        Returns:
            Popen object of tcpdump process
        """
        assert self._record_handle is None

        cmd = ["tcpdump", self.iface.ifname]
        if count is not None:
            cmd.append(str(count))
        if timeout is not None:
            cmd.append("--timeout")
            cmd.append(str(timeout))
        cmd = self._wrap_command(cmd)
        if filename is None:
            self.logger.debug("running %s", cmd)
            self._record_handle = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        else:
            with open(filename, "wb") as outdata:
                self.logger.debug("running %s", cmd)
                self._record_handle = subprocess.Popen(cmd, stdout=outdata, stderr=subprocess.PIPE)

        # wait for capture start
        stderr = b""
        while True:
            line = self._record_handle.stderr.readline()
            if not line:  # process ended prematurely
                try:
                    self._stop(self._record_handle)
                except subprocess.CalledProcessError as e:
                    # readd consumed stderr to exception
                    e.stderr = stderr
                    raise

                raise ExecutionError(f"tcpdump exited before emitting 'tcpdump: listening on': {stderr}")

            if line.startswith(b"tcpdump: listening on"):
                break

            # collect and log other lines in stderr before capturing has started
            stderr += line
            self.logger.warning(line.decode().rstrip())

        return self._record_handle

    @Driver.check_active
    @step(args=["timeout"])
    def stop_record(self, *, timeout=None):
        """
        Stops previously started tcpdump on bound network interface resource.

        Args:
            timeout (int): optional, maximum number of seconds to wait for the tcpdump process to
                           terminate
        """
        try:
            self._stop(self._record_handle, timeout=timeout)
        except subprocess.TimeoutExpired:
            # If live streaming packets, there is no reason to wait for tcpdump
            # to finish, so expect a timeout if piping to stdout
            if self._record_handle.stdout is None:
                raise
        finally:
            self._record_handle = None

    @contextlib.contextmanager
    def record(self, filename, *, count=None, timeout=None):
        """
        Context manager to start/stop tcpdump on bound network interface resource.

        Either count or timeout must be specified.

        Args:
            filename (str): name of a file to record to, or None to live stream packets
            count (int): optional, exit after receiving this many number of packets
            timeout (int): optional, number of seconds to capture packets before tcpdump exits
        Returns:
            Popen object of tcpdump process. If filename is None, packets can be read from stdout
        """
        assert count or timeout

        try:
            yield self.start_record(filename, count=count, timeout=timeout)
        finally:
            self.stop_record(timeout=0 if filename is None else None)

    @Driver.check_active
    @step(args=["filename"])
    def start_replay(self, filename):
        """
        Starts tcpreplay on bound network interface resource.

        Args:
            filename (str): name of a file to replay from
        Returns:
            Popen object of tcpreplay process
        """
        assert self._replay_handle is None

        if isinstance(self.iface, NetworkResource):
            mf = ManagedFile(filename, self.iface)
            mf.sync_to_resource()
            cmd = self._wrap_command(["tcpreplay", self.iface.ifname])
            cmd += ["<", shlex.quote(mf.get_remote_path())]
            self.logger.debug("running %s", cmd)
            self._replay_handle = subprocess.Popen(cmd, stderr=subprocess.PIPE)
        else:
            cmd = self._wrap_command(["tcpreplay", self.iface.ifname])
            with open(filename, "rb") as indata:
                self.logger.debug("running %s", cmd)
                self._replay_handle = subprocess.Popen(cmd, stdin=indata)

        return self._replay_handle

    @Driver.check_active
    @step(args=["timeout"])
    def stop_replay(self, *, timeout=None):
        """
        Stops previously started tcpreplay on bound network interface resource.

        Args:
            timeout (int): optional, maximum number of seconds to wait for the tcpreplay process to
                           terminate
        """
        try:
            self._stop(self._replay_handle, timeout=timeout)
        finally:
            self._replay_handle = None

    @contextlib.contextmanager
    def replay(self, filename, *, timeout=None):
        """
        Context manager to start/stop tcpreplay on bound network interface resource.

        Args:
            filename (str): name of a file to replay from
            timeout (int): optional, maximum number of seconds to wait for the tcpreplay process to
                           terminate
        """
        try:
            yield self.start_replay(filename)
        finally:
            self.stop_replay(timeout=timeout)

    @Driver.check_active
    @step()
    def get_statistics(self):
        """
        Returns basic interface statistics of bound network interface resource.
        """
        cmd = ["ip", "--json", "-stats", "-stats", "link", "show", self.iface.ifname]
        output = processwrapper.check_wrapped_output(self.iface, cmd, loglevel=logging.DEBUG)
        return json.loads(output)[0]

    @Driver.check_active
    def get_address(self):
        """
        Returns the MAC address of the bound network interface resource.
        """
        return self.get_statistics()["address"]

    @Driver.check_active
    @contextlib.contextmanager
    def _netns(self, host):
        with AgentWrapper(host) as wrapper:
            ns = wrapper.load("netns")
            ns.unshare()
            yield ns

    @staticmethod
    def _forward_died(proc):
        """Return True when a tap forward process has already exited."""
        return proc is not None and proc.poll() is not None

    def _wait_for_macvtap(self, remote_ns, remote_fwd, timeout=30.0):
        """Wait until the remote macvtap interface shows up in the namespace."""
        to = Timeout(float(timeout))
        while True:
            # Check the forward process first, so a dead forwarder raises an
            # ExecutionError with its exit code instead of causing a timeout.
            if self._forward_died(remote_fwd):
                raise ExecutionError(
                    f"Remote tap forward {remote_fwd.pid} died with exit code "
                    f"{remote_fwd.returncode} during setup"
                )

            for link in remote_ns.get_links():
                if link["ifname"] == "macvtap0":
                    self.logger.debug("Remote macvtap MAC address is %s", link["address"])
                    return link["address"]

            if to.expired:
                raise TimeoutError("Timeout waiting for remote macvtap to be established")

            time.sleep(0.1)

    def _has_tentative_address(self, ns):
        """Return True while the namespace interface still has tentative addresses."""
        data = json.loads(
            ns.run(
                ["ip", "-j", "addr", "show", "dev", ns.intf],
                check=True,
                stdout=subprocess.PIPE,
            ).stdout
        )
        return any(addr.get("tentative", False) for addr in data[0].get("addr_info", []))

    def _wait_for_ipv6(self, ns, remote_fwd, local_fwd, timeout=30.0):
        """Wait for IPv6 address negotiation (DAD) in the local namespace."""
        to = Timeout(float(timeout))
        while True:
            # A dead forwarder must surface as an ExecutionError containing the
            # exit code, even when the timeout would expire in the same round.
            if self._forward_died(remote_fwd):
                raise ExecutionError(
                    f"Remote tap forward {remote_fwd.pid} died with exit code "
                    f"{remote_fwd.returncode} during setup"
                )
            if self._forward_died(local_fwd):
                raise ExecutionError(
                    f"Local tap forward {local_fwd.pid} died with exit code "
                    f"{local_fwd.returncode} during setup"
                )

            if not self._has_tentative_address(ns):
                return

            if to.expired:
                raise TimeoutError("Timeout waiting for IPv6 address negotiation to finish")

            time.sleep(0.1)

    @Driver.check_active
    @step()
    @contextlib.contextmanager
    def setup_netns(self, mac_address=None):
        if not isinstance(self.iface, RemoteNetworkInterface):
            # The default namespace needs no forwarders, tap descriptors or
            # helper processes, so nothing has to be torn down here.
            yield DefaultNetNamespace(intf=self.iface.ifname)
            return

        # Everything acquired below registers a cleanup callback. The
        # ExitStack therefore runs the same teardown on the success path, on
        # setup failures (timeouts, dead forwarders) and when the caller raises
        # inside the with block.
        with contextlib.ExitStack() as ctx:
            remote_ns = ctx.enter_context(self._netns(self.iface.host))
            local_ns = ctx.enter_context(self._netns(None))

            cmd = [
                "-d",
                "ns-macvtap",
                self.iface.ifname,
                str(remote_ns.get_pid()),
            ]
            if mac_address:
                cmd.append("--mac-address")
                cmd.append(mac_address)

            # Start tap forward in remote namespace
            cmd = self._wrap_command(cmd)
            self.logger.debug("running %s", cmd)
            remote_fwd = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stdin=subprocess.PIPE,
            )
            ctx.callback(_terminate_forward, remote_fwd)
            self.logger.debug("Started remote tap forward '%s'", " ".join(remote_fwd.args))

            r_macaddr = self._wait_for_macvtap(remote_ns, remote_fwd)

            _, fd = local_ns.create_tun(address=r_macaddr)
            # Closing the wrapper on teardown closes the tap file descriptor.
            tun_file = ctx.enter_context(os.fdopen(fd))

            links = local_ns.get_links()
            link_names = [link["ifname"] for link in links]
            assert "tap0" in link_names

            cmd = local_ns.get_prefix() + ["labgrid-tap-fwd", str(tun_file.fileno())]
            self.logger.debug("running %s", cmd)
            local_fwd = subprocess.Popen(
                cmd,
                stdin=remote_fwd.stdout,
                stdout=remote_fwd.stdin,
                pass_fds=(tun_file.fileno(),),
            )
            ctx.callback(_terminate_forward, local_fwd)
            self.logger.debug("Started local tap forward '%s'", " ".join(local_fwd.args))

            # Close the parent's copies of the remote forward pipes now that
            # the local forward owns them. _terminate_forward() tolerates the
            # already closed streams during teardown.
            remote_fwd.stdin.close()
            remote_fwd.stdout.close()

            ns = NetNamespace(local_ns)
            # Release every socket created in the namespace on teardown, in
            # addition to closing the individual NSSocket objects.
            ctx.callback(ns.close_all_sockets)

            self._wait_for_ipv6(ns, remote_fwd, local_fwd)

            yield ns
