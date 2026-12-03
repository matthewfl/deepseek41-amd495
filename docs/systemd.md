# User service

`ds41-server.service` runs the ordinary public launcher as the current user. It
uses `config/local.toml`, including server-owned checkpoint preparation, the
existing adaptive state, MTP and image support. It does not introduce another
configuration or copy of the model.

On this machine the unit is installed as a symlink at
`~/.config/systemd/user/ds41-server.service` pointing to
`deploy/systemd/ds41-server.service` in this checkout. It is **not enabled for
automatic startup**. Start and stop it manually:

```sh
systemctl --user start ds41-server
systemctl --user status ds41-server
journalctl --user -u ds41-server -f
systemctl --user stop ds41-server
```

After changing `config/local.toml`, use `systemctl --user restart ds41-server`.
After rebuilding, restart to use the new executable. After editing the unit,
run `systemctl --user daemon-reload` before restarting.

The API listens at `http://127.0.0.1:8142` with the current local configuration.
`active (running)` means the process has started, **not that model loading is
finished**. Startup reads roughly 166 GB of resident data and can take several
minutes. Wait for inference readiness rather than only a listening socket:

```sh
curl --fail http://127.0.0.1:8142/ready
```

The unit grants unlimited memlock and 524288 file descriptors, matching the
current user manager's allowed limits. It retains the user's existing GPU group
access. The launcher still takes the shared `~/.cache/ds41-gpu.lock`; stop the
service before GPU experiments or a separate manual DS41 launch. Do not run
Halogen alongside DS41: each expects most of the machine's available memory.

Failures restart after 30 seconds, limited to three starts per 30 minutes.
After fixing a repeated startup failure, run:

```sh
systemctl --user reset-failed ds41-server
systemctl --user start ds41-server
```

A normal `stop` sends SIGINT to the service's process group and does not restart
it. The stop timeout is 90 seconds. Logs go to the user journal. No root commands,
login linger changes, or boot enablement were needed on this machine.

## Installing from another checkout

The supplied unit assumes the checkout is `~/ds41-adaptive-runtime`, the explicit
destination in the README clone command, with its Python environment and native
binaries already built. To install it manually:

```sh
mkdir -p ~/.config/systemd/user
ln -s ~/ds41-adaptive-runtime/deploy/systemd/ds41-server.service \
  ~/.config/systemd/user/ds41-server.service
systemd-analyze --user verify ~/.config/systemd/user/ds41-server.service
systemctl --user daemon-reload
```

Do not overwrite an existing customized unit. Review the paths if using a
different checkout location. Installing the link alone does not enable startup.

## Validation on this machine

On 10 November 2026, unit verification and the real start/stop cycle passed.
The service reused prepared artifacts after model cleanup, finished initialization
in about five minutes, and answered “6 + 7” with “13” in 1.81 seconds. MTP ran
for that text request. `systemctl --user stop ds41-server` completed cleanly with
`Result=success`, zero restarts and no remaining server process. The service was
left stopped and linked, without a default-target enablement link. The exact
HTTP receipt is in `~/.cache/disk-cleanup-2026-11-10/service-smoke.json`.
