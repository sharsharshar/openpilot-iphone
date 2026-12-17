"""Compare the OLD-model re-run of the 1.0 repeat (<clip>/calibration/results_old/) with the tables printed in the old sections of RESULTS.md:
the frame / sign check (48 rows), Experiment 1 (6 rows) and Experiment 2a (6 rows). Tolerance: the last printed digit.
Usage: python -I check_old_reproduction.py RESULTS.md name=<clip dir> ...     (no cal_common import; prints the differences, then the counts)"""
import json, re, sys
txt = open(sys.argv[1]).read().split("# openpilot 1.0 model")[0]      # old sections only
clips = dict(a.split("=", 1) for a in sys.argv[2:]); names = list(clips)
J = lambda n, f: json.load(open(f"{clips[n]}/calibration/results_old/{f}.json"))
S = {n: J(n, "summary") for n in names}; O = {n: J(n, "obs_check") for n in names}
bad = tot = 0
for ln in txt.split("### Frame / sign check")[1].split("Fixed zero warp")[0].splitlines():
    m = re.match(r"\| (\w+) \| (yaw|pitch)([+-]\d) \([-\d.]+\) \| ([-\d.]+) / ([-\d.]+) \| ([-\d.]+) / ([-\d.]+) \| ([-\d.]+) \|", ln)
    if not m or m.group(1) not in S: continue
    n, k = m.group(1), m.group(2) + m.group(3); v = S[n]["sign"][k]; tot += 1
    mine = v["obs_pitch_yaw_deg_median"] + v["new_minus_logged_pitch_yaw_deg_median"]; old = [float(x) for x in m.groups()[3:7]]
    if any(abs(a - b) > 1.1e-2 for a, b in zip(mine, old)) or abs(v["fraction_of_offset_removed"] - float(m.group(8))) > 1.1e-3: bad += 1; print("DIFF frame check", n, k, mine, old)
print("frame / sign check rows compared:", tot, "differences:", bad); bad = tot = 0
for ln in txt.split("### Experiment 1:")[1].split("All frames")[0].splitlines():
    m = re.match(r"\| (\w+) \| (\d+) \| ([-\d.]+) \| ([-\d.]+) \| ([-\d.]+) \| ([-\d.]+) \|", ln)
    if not m or m.group(1) not in S: continue
    g = O[m.group(1)]["ours"]["gated"]; tot += 1; old = [float(x) for x in m.groups()[1:]]
    mine = [g["n"], g["pitch_bias_deg"], g["pitch_std_deg"], g["yaw_bias_deg"], g["yaw_std_deg"]]
    if mine[0] != old[0] or any(abs(a - b) > 1.1e-3 for a, b in zip(mine[1:], old[1:])): bad += 1; print("DIFF experiment 1", m.group(1), mine, old)
print("experiment 1 rows compared:", tot, "differences:", bad); bad = tot = 0
for ln in txt.split("### Experiment 2a:")[1].split("### Experiment 2b")[0].splitlines():
    m = re.match(r"\| (\w+) \| [-\d./ ]+ \| ([-\d./ ]+) \| ([-\d./ ]+) \| ([-\d./ ]+) \| ([-\d./ ]+) \| ([-\d./ ]+) \| (\d+) \| (\d+) \| (\w+) \((\d+) %\) \| (\d+) \|", ln)
    if not m or m.group(1) not in S: continue
    r = S[m.group(1)]["runs"]["cl1_zero"]; tot += 1
    for t, cell in zip(("5", "10", "15", "20", "30"), m.groups()[1:6]):
        a = [float(x) for x in cell.split("/")]
        if abs(a[0] - r["used_err_at_t_s_pitch_yaw"][t][0]) > 6e-3 or abs(a[1] - r["used_err_at_t_s_pitch_yaw"][t][1]) > 6e-3: bad += 1; print("DIFF experiment 2a", m.group(1), t)
    if (int(m.group(7)), int(m.group(8)), int(m.group(10)), int(m.group(11))) != (r["gated_total"], r["final_valid_blocks"], r["final_cal_perc"], r["seeded_at_step"]): bad += 1; print("DIFF experiment 2a counts", m.group(1))
print("experiment 2a rows compared:", tot, "differences:", bad)
