import sys
p=sys.argv[1]; s=open(p).read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt, (a[:80], s.count(a))
    s=s.replace(a,b)
rep("    if (SKY_ORDER == 2) { for (int k = nk - 1; k >= 1; k--) { seg(FB(k) + 6, 3); seg(FB(k), 6); } seg(FB(0), 6); seg(FB(0) + 6, 3); }",
    "    if (SKY_ORDER == 2) { for (int k = nk - 1; k >= 1; k--) { if ((nk - 1 - k) & 1) { seg(FB(k), 6); seg(FB(k) + 6, 3); } else { seg(FB(k) + 6, 3); seg(FB(k), 6); } }\n        seg(FB(0), 6); seg(FB(0) + 6, 3); }")
rep("    for (int k = nk - 1; k >= 1; k--) { seg(FB(k) + 6, 3); seg(FB(k), 6); }\n",
    "    for (int k = nk - 1; k >= 1; k--) { if ((nk - 1 - k) & 1) { seg(FB(k), 6); seg(FB(k) + 6, 3); } else { seg(FB(k) + 6, 3); seg(FB(k), 6); } }\n")
rep("""#endif                           // 2: frames newest first, each v then theta p (v of frames >= 1 couple only to neighbours through the
                                 //    IMU factors: eliminated early they fill little), then theta p and v of frame 0 (prior), shared last""",
"""#endif                           // 2: frames newest first, v and theta p blocks alternating v tp | tp v | v tp ... (v of frames >= 1
                                 //    couple only to neighbours through the IMU factors: eliminated early they fill little; pairs of
                                 //    equal blocks give longer row runs), then theta p and v of frame 0 (prior), shared last""")
new=open(sys.argv[2]).read()
i=s.index("template <int R> static inline void skf_rows(")
j=s.index("static void skf_solve(double* x) {")
k=s.index("\n#endif\n", j)
s=s[:i]+new+s[k:]
i=s.index("// R rows (stride LD) dot b over m chunks of 8 elements; one f64x2 accumulator per row")
j=s.index("// copy helpers: H rows")
s=s[:i]+s[j:]
open(p,'w').write(s)
