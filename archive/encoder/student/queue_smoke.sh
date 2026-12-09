#!/bin/bash
# smoke-index plumbing runs (v0), smallest first
cd /var/tmp/realism-94445/enc
TAG=S0 bash student/run_student.sh student/configs/student-smoke.yaml 45 name=student-S0-v0 model.student=S0
TAG=S1 bash student/run_student.sh student/configs/student-smoke.yaml 45 name=student-S1-v0 model.student=S1
