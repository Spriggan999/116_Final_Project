from imu2 import *
ref=ate(const())
report(ate(yaw_follow()),'yaw-only s.9 w.8 sig.02 lam.02',ref)
report(ate(yaw_follow(feat=2)),'yaw-only |w| feat',ref)
report(ate(yaw_follow(bias_y=np.load('bias_true.npy')[:,1])),'yaw-only oracle bias',ref)
