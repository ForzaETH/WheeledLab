# Custom ForzaETH Installation Guide

Install UV:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
then source.

Clone this repo and go into it:
```bash
git clone git@github.com:ForzaETH/WheeledLab.git
cd WheeledLab; git checkout dev
```

Install Isaac sim in a virtual environment:
```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install --upgrade pip
uv pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install "isaacsim[all,extscache]==4.5.0" --extra-index-url https://pypi.nvidia.com
```

Clone IsaacLab exactly at the same level as this repo:
```bash
git clone --branch v2.0.2 git@github.com:isaac-sim/IsaacLab.git ../IsaacLab
```
patch isaaclab.sh with a uv abilitated one:
```bash
cp ./isaaclab.sh ../WheeledLab/
```

then install isaaclab, all the isaaclab extensions and the vscode settings:
```bash
cd ../IsaacLab
./isaaclab.sh -i
```

install the WheeledLab extension:
```bash
cd ../WheeledLab
uv pip install -e source/wheeledlab
uv pip install -e source/wheeledlab_assets
uv pip install -e source/wheeledlab_rl
uv pip install -e source/wheeledlab_tasks
```
