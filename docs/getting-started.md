# Getting Started

## Installation instructions

Download the latest pre-built package for your platform from the [releases page](https://github.com/Agile-Software-Development-2026-2027/physics-3d-group-7/releases/tag/latest), then install it as follows, depending on your platform:

- Ubuntu & Debian

    ```bash
    sudo apt install ./apkit4d_*.deb
    ```

    Note, the `./` is very important here.

- Arch Linux

    ```bash
    sudo pacman -U apkit4d-*.pkg.tar.zst
    ```

- Windows: double-click on the `.msi` and follow the setup wizard.

Once installed, you will be able to run `apkit4d` from the terminal and the app will be also available as a desktop application.

## Run from source

### Requirements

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

### Get the sources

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

### How to update the app

To get the latest changes run

```bash
git pull origin main
```

and restart the app with the updated sources.
