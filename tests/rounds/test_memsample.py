import memsample


def test_parse_status():
    text = "Name:\tpython\nVmHWM:\t 2097152 kB\nVmRSS:\t 1048576 kB\nRssAnon:\t 524288 kB\nRssFile:\t 4 kB\n"
    st = memsample.parse_status(text)
    assert st["VmHWM"] == 2.0 and st["VmRSS"] == 1.0 and st["RssAnon"] == 0.5


def test_job_name():
    cmd = "python\0-u\0simulations/approximate_hits/online_sim.py\0--out\0/data/runs/final/r1/triviaqa/job_a\0--seed\0 0\0"
    assert memsample.job_name(cmd) == "job_a"
