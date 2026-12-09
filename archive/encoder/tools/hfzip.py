"""enc/tools/hfzip.py (encdata): read single members of large zip files on the Hugging Face hub with HTTP range requests
(no full download). z = open_zip('theairlabcmu/tartanair2', 'Env/Data_hard/image_lcam_front.zip'); z.namelist(); z.read(name)
Uses huggingface_hub's HfFileSystem (the login in $HF_HOME is used implicitly if present; never printed)."""
import zipfile
from huggingface_hub import HfFileSystem

_fs = None


def fs():
    global _fs
    if _fs is None:
        _fs = HfFileSystem()
    return _fs


def open_zip(repo, path, repo_type='datasets', block_size=4 * 2 ** 20):
    f = fs().open(f'{repo_type}/{repo}/{path}', 'rb', block_size=block_size, cache_type='readahead')
    return zipfile.ZipFile(f)
