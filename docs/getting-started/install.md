# Install

## Requirements

- **Python 3.12 or newer.**
- A **C++ toolchain**. The monitoring engine, `stlrom`, is published on PyPI as
  source only, so pip compiles it during the install. On Debian/Ubuntu:

    ```bash
    sudo apt install build-essential
    ```

    CMake is provided by the Python build backend and does not have to be
    installed separately. Expect the first install to take a few minutes longer
    than a pure-Python package. A source checkout built with `uv sync` compiles
    `stlrom` the same way and needs the same toolchain.

## From PyPI

```bash
pip install rlrom
```

This installs the `rlr` command and the library's runtime dependencies
(gymnasium, stable-baselines3, sb3-contrib, polars, matplotlib, …).

Verify the install:

```bash
rlr --help
```

## Optional extras

Some case studies need an environment that is too heavy to be a base
dependency. Install the matching extra:

| Extra | Adds | Used by |
|---|---|---|
| `notebooks` | `jupyter`, `plotly`, `kaleido`, `ipympl` | the `.ipynb` examples |
| `highway-env` | [highway-env](https://github.com/Farama-Foundation/HighwayEnv) | [Highway-env example](../examples/highway-env.md) |
| `mujoco` | MuJoCo and the Gymnasium MuJoCo environments | [MuJoCo example](../examples/mujoco.md) |
| `metadrive` | [MetaDrive](https://metadrive-simulator.readthedocs.io/) driving simulator | [MetaDrive example](../examples/metadrive.md) |
| `jax` | SBX (JAX) algorithms and the TensorFlow stack | algorithm coverage |
| `morl` | multi-objective algorithms (`morl-baselines`, `mo-gymnasium`) | multi-objective configs |
| `old_gym` | legacy `gym` 0.26 | old environments |

```bash
pip install "rlrom[mujoco]"
```

!!! warning "MetaDrive"

    The `metadrive` extra resolves the simulator from git, not from PyPI: the
    0.4.3 release pins `panda3d==1.10.13` and `requires-python <3.12`, while
    the same version on `main` accepts newer Python. Its ~170 MB of assets are a
    separate download that happens on first use.

## From a source checkout

The repository is managed with [uv](https://docs.astral.sh/uv/), a package and
environment manager that creates the virtual environment, installs the
dependencies and runs the commands, so a checkout needs no `pip`, no manual
`venv` and no activation step. [Install
uv](https://docs.astral.sh/uv/getting-started/installation/) first: one command
on macOS, Linux and Windows. Then:

```bash
git clone git@gricad-gitlab.univ-grenoble-alpes.fr:donzeal/rlrom.git
cd rlrom
uv sync --extra mujoco       # create .venv: rlrom plus the extras you need
uv run --extra mujoco rlr --help
uv run --no-sync --with pytest python -m pytest tests/   # 192 tests, no downloads
```

!!! tip

    `uv sync` installs into `.venv/` at the repository root, and `uv run` runs a
    command from there. Command examples elsewhere in this documentation are
    written as bare `rlr …`; from a checkout they read `uv run --extra mujoco rlr
    …`, with the extra you installed. `uv run` first syncs `.venv` to exactly
    what the command asks for, so an extra has to be named there as well, and a
    plain `uv run` removes one it does not name. `--no-sync` skips that sync and
    leaves the environment untouched, given the `uv sync` above; `--with pytest`
    injects the test runner, which is not a runtime dependency.
