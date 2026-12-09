# minimal local stand-in for iopath.common.file_io.g_pathmgr (only .open is used by SAM 2's hieradet, and only when
# weights_path is set, which our configs never do)
class _PM:
    def open(self, p, mode='r', **kw):
        return open(p, mode, **kw)
    def exists(self, p):
        import os; return os.path.exists(p)
g_pathmgr = _PM()
