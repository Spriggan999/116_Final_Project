# Infinigen (bpy 4.2, Python 3.11) into $IG_ROOT (default /var/tmp/realism-94445/ig, survives disconnects).
set -x
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
[ -x ${IG_ROOT:-/var/tmp/realism-94445/ig}/uvpkg/bin/uv ] || $PY -m pip install -q uv --target ${IG_ROOT:-/var/tmp/realism-94445/ig}/uvpkg
export UV_CACHE_DIR=${IG_ROOT:-/var/tmp/realism-94445/ig}/uvcache UV_PYTHON_INSTALL_DIR=${IG_ROOT:-/var/tmp/realism-94445/ig}/pythons PATH=${IG_ROOT:-/var/tmp/realism-94445/ig}/uvpkg/bin:$PATH PYTHONPATH=${IG_ROOT:-/var/tmp/realism-94445/ig}/uvpkg
mkdir -p ${IG_ROOT:-/var/tmp/realism-94445/ig} && cd ${IG_ROOT:-/var/tmp/realism-94445/ig}
uv python install 3.11
uv venv -p 3.11 ${IG_ROOT:-/var/tmp/realism-94445/ig}/venv
[ -d infinigen ] || git clone --depth 1 https://github.com/princeton-vl/infinigen.git
cd infinigen
. ${IG_ROOT:-/var/tmp/realism-94445/ig}/venv/bin/activate
uv pip install -e ".[terrain]" 2>&1 | tail -3
python -c "import bpy, infinigen; print('bpy', bpy.app.version_string, 'infinigen ok')"
echo INSTALL DONE
