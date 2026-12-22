# Developing

Use a virtualenv, typically .venv managed by uv, and activate it before running anything.

For quick code hygiene tests, run the `./fix_check_all.sh` in an activated env.

To run tests, run pytest.

## ACP tool demo

With `OPENROUTER_API_KEY` set, configure your ACP client to launch the demo
inside your sandbox:

```sh
python examples/classic_theatre/acp_demo.py
```

The ACP client can switch between three modes in the same session:

- **Example** (default): `calculator` and `clock`.
- **Plan**: `read` for inspecting the workspace.
- **Build**: `read`, `bash`, `edit`, `job_wait`, and `job_kill`.

Each mode has its own system prompt and tool set. A mode change takes effect
on the next turn. Model and thinking effort are also selectable per session.

Long-running commands return a job ID with the output so far. The model can
wait for the job or stop it, and ACP clients can stop its terminal. The demo
retains full text output in a temporary directory accessible to Bash until
the session closes. A `Runner` keeps only a bounded preview by default.

To register your own tool, pair an inference `Tool` (name, description, and
parameter schema) with an async generator in a `ToolDef`. The session `Runner`
handles output limits, optional log files, and foreground timeouts for that
tool as well. Tools can yield text, bytes, or `Media` attachments. Register
`job_tools(runner)` to give the model tools for waiting on or stopping jobs.
When using `run_acp_stdio`, pass the regular tools and select which modes get
those job controls with `job_control_modes`. The helper creates the runner
and binds the job controls for each ACP session.
