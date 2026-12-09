until grep -q "QUEUE DONE" logs/queue_misc1.log 2>/dev/null; do sleep 5; done
P=/var/tmp/novel-approaches-94445/private bash /var/tmp/novel-approaches-94445/private/ig_queue.sh jobs_misc2.txt > logs/queue_misc2.log 2>&1
