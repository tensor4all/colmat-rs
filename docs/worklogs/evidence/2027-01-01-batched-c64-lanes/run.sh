B=$1; R=${2:-200}
for w in 1 2 4 8; do echo "load $(cut -d' ' -f1-2 /proc/loadavg)"; timeout 60 taskset -c 4-$((3+w)) $B -w $w -r $R; done
echo "== separate processes, 1 thread each, 2 items each"
for p in 1 2 4 8; do s=$(( $(date +%s%3N) + 400 )); echo "processes=$p"
 for i in $(seq 0 $((p-1))); do taskset -c $((4+i)) $B -b 2 -solo-ms 1500 -start-ms $s & done; wait; done
echo "load $(cut -d' ' -f1-2 /proc/loadavg)"
