# Security

OpenFleetAGV is a warehouse **simulator**. The safety-scanner logic is an emulation, not a
safety function. A contact between a simulated robot and a simulated person is a bug in the
model, and it belongs in a normal issue, not in a vulnerability report. What the learned
models score on synthetic data is not a vulnerability either. The gaps are listed in
[docs/limitations.md](docs/limitations.md).

## What to report

Report a problem here when it lets someone reach the demo beyond the machine it runs on, read
or write files outside the dashboard build, or inject into a command the demo runs. The
dashboard file route is tested against paths that climb out of `web/dist`.

## How the demo is exposed

The HTTP API, the dashboard and the MQTT broker have **no authentication**.

* `make demo` and `openfleet demo` bind them to `127.0.0.1`.
* `openfleet fleet --http-host` and `openfleet --host` change those addresses. `0.0.0.0` serves
  every interface. Do that only on a network you trust, and do not put port 8000 or 1883 on the
  public internet.
* Docker Compose publishes port 8000 on `127.0.0.1` of the host. Inside the container the
  process listens on all interfaces, which is what makes the published port work. Publishing
  `0.0.0.0:8000:8000` removes the loopback limit.
* The MQTT broker accepts anonymous clients on the address it binds.
* A browser page on another site cannot open the live WebSocket: `Origin` is accepted only from
  localhost or from an IP address. The HTTP API does not have that check. Browsers still cannot
  read its JSON from another site (no CORS), but any program that can reach the port can call it.
* OpenAPI is served at `/docs`.

## Reporting

Use [private vulnerability reporting](https://github.com/gonzalocolina/OpenFleetAGV/security/advisories/new)
on this repository. Please do not open a public issue for something that is still exploitable
on the default bind.

There is no bug bounty. A fix will be credited if you want it to be.
