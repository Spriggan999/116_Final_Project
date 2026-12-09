class BlockDiagonalMask:
    def __init__(self, q, k):
        self.q_seqlen = list(int(x) for x in q); self.kv_seqlen = list(int(x) for x in (k if k is not None else q))
    @classmethod
    def from_seqlens(cls, q_seqlen, kv_seqlen=None):
        return cls(q_seqlen, kv_seqlen)
