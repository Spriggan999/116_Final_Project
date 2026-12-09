# source this: shared environment for encdata tools (and usable by the trainers)
export ENC=/var/tmp/realism-94445/enc
export PYTHONPATH=$ENC/pydeps:$ENC/lib:$PYTHONPATH        # pydeps FIRST: numpy 2.3.5 (myenv's numpy 2.2.6 + Python 3.14 corrupts arrays, see PROGRESS_encdata.txt)
export PY=$HOME/.conda/envs/myenv/bin/python
export WANDB_DIR=$ENC/wandb WANDB_CACHE_DIR=$ENC/wandb/cache WANDB_CONFIG_DIR=$ENC/wandb/config WANDB_DATA_DIR=$ENC/wandb/data
export XDG_CACHE_HOME=$ENC/cache/xdg PIP_CACHE_DIR=$ENC/cache/pip TORCH_HOME=$ENC/cache/torch HF_HOME=/var/tmp/realism-94445/hf MPLCONFIGDIR=$ENC/cache/mpl
