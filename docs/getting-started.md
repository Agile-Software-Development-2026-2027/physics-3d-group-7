# Getting started

## Requirements

Install [uv](https://docs.astral.sh/uv/getting-started/installation/):

- Unix-like systems (Linux, macOS):

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

- Windows (PowerShell):

    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

- macOS (Homebrew):

    ```bash
    brew install uv
    ```

## Get the sources

Clone the project repository:

```bash
git clone https://github.com/Agile-Software-Development-2026-2027/physics-3d-group-7.git
```

When cloning completes move into the project directory so that all subsequent
commands are run inside of it

```bash
cd physics-3d-group-7
```

## Run ApKit4D

Start the application with:

```bash
uv run apkit4d
```

<details>
<summary>Alternatively, it is possible to run it with standard Python.</summary>

```bash
python -m venv .venv # create a Python virtual environment
source .venv/bin/activate # activate the venv
python -m pip install --upgrade pip # install pip itself
python -m pip install . # install the project's dependencies
python -m apkit4d # run the app
# execute 'deactivate` to leave the venv
```

</details>

To run the graphical user interface (GUI) directly:

```bash
uv run apkit4d gui
```

For command-line processing, use the pipeline command:

```bash
uv run apkit4d pipeline --help
```

## Install on Linux desktop

To install ApKit4D as a desktop app run:

```bash
scripts/install.sh install
```

This will install ApKit4D as a `uv tool`, and will add the `.desktop` entry and app icon under the `$HOME/.local` of the current user.

To uninstall everything run:

```bash
scripts/install.sh uninstall
```

After installation the `apkit4d` executable will be available[^1].

[^1]: It will also be possible to run it as a uv tool from anywhere: `uv tool run apkit4d`.

> [!WARNING]
> If `$HOME/.local/bin` is not in `$PATH` none of this will work.

## How to update the app

To get the latest changes run

```bash
git pull origin main
```

and restart or reinstall the app with the updated sources.
