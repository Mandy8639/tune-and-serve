# Setup

## Modal CLI (this VM)

The Modal CLI runs from an isolated venv inside this repo (not committed —
`.venv/` is gitignored):

```bash
python3 -m venv .venv
.venv/bin/pip install 'modal[api-proxy-support]'
# Modal 1.7.0's proxy support imports `python_socks.async_`, which
# python-socks 3.x removed — pin the 2.x line:
.venv/bin/pip install 'python-socks[asyncio]>=2.5,<3'
.venv/bin/modal --version   # modal client version: 1.7.0
```

The `api-proxy-support` extra is required in this VM because outbound traffic
goes through an HTTP proxy; without it the client fails with
"'python-socks' package is not installed".

## Token link flow

Authentication is a one-time browser authorization — no token value is ever
typed, pasted, or stored in this repo:

1. Start the flow in the VM: `.venv/bin/modal token new`
   The CLI prints a one-time authorization URL (`https://modal.com/token-flow/…`)
   and waits.
2. Open that URL in a browser signed in to the Modal workspace **mandy8639**
   and approve. (The URL is a short-lived flow link, not the token itself.)
3. The CLI receives the credentials and writes them to the VM-local Modal
   config at `~/.modal.toml` (profile: `mandy8639`). Verify with
   `.venv/bin/modal profile list` / `.venv/bin/modal token info` — these show
   the token ID and workspace, never the secret.

Rules:

- The token lives **only** in `~/.modal.toml` on the VM. Never commit
  `~/.modal.toml`, a token ID/secret pair, or any `.env` containing them.
- Check `git status` before every commit; credentials must never appear in
  the repo, logs, or reports.
- To revoke/replace: `modal token new --delete-existing`, or delete the token
  from the Modal dashboard (Settings → API Tokens).

## GPU phases

Phase 1+ commands (`serve/`, `bench/`, `train/`) assume the token link above
is complete. Budget guardrails from the build plan still apply: $75 hard cap
for the whole project; the workspace is on Modal Starter with the $30/mo
credit unlocked by the payment method on file.
