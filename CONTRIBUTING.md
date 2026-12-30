# Contributing

Create a topic branch from the latest `main` and open a pull request.
GitHub requires a pull request for changes to `main` and blocks force pushes
and deletion of that branch.

## Local Git hook

Run this once per clone from the repository root to enable the local guard.

```sh
git config --local core.hooksPath .githooks
```

If you already use Git hooks, integrate `.githooks/prepare-commit-msg` into
your existing hook chain instead of replacing it.

The hook stops local commits on `main`. For commits made in a Codex session
with `CODEX_THREAD_ID` set, it also adds the following Git trailer unless
already present.

```text
Co-authored-by: Codex <noreply@openai.com>
```

For Codex-assisted changes committed outside that session, include the same
trailer once. Check that it survives a squash merge. Leave it off commits
made without Codex assistance.
