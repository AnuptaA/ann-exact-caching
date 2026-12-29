import vark_r250


def test_cells():
    assert vark_r250.cells("spacev") == [("spacev-aker-0.99", 0.01)]
    assert vark_r250.cells("medrag") == [("medrag-ip-100k", 0.001)]
    assert vark_r250.cells("triviaqa") == [("triviaqa-ip-0.6", 0.01)]
    assert vark_r250.cells("laion") == []


def test_k_sets():
    assert vark_r250.k_sets(100) == ["k=100", "ball_k_series=True", "og_admit_all=200", "core_ef2=2048"]
    assert vark_r250.k_sets(5)[2] == "og_admit_all=10"


def test_label_sets():
    assert vark_r250.label_sets("a", 100)[0].endswith("backends/a-k100/diskann.npz")
    assert vark_r250.label_sets("a", 5) == []


def test_expected():
    names = vark_r250.make_expected("r")("triviaqa", "triviaqa-ip-0.6", 0.01)
    assert "triviaqa-ip-0.6_k5_s0/DONE" in names and "triviaqa-ip-0.6_k100_s0/job.json" in names
