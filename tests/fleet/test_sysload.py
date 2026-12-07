from pathlib import Path

from openfleet.fleet.sysload import CpuSampler, _read_proc_stat


def _stat(path: Path, user: int, idle: int) -> None:
    path.write_text(f"cpu  {user} 0 0 {idle} 0 0 0 0 0 0\ncpu0 0 0 0 0 0 0 0 0 0 0\n")


def test_reads_busy_and_total(tmp_path):
    stat = tmp_path / "stat"
    _stat(stat, user=300, idle=700)
    assert _read_proc_stat(stat) == (300, 1000)


def test_fraction_over_the_last_period(tmp_path):
    stat = tmp_path / "stat"
    _stat(stat, user=0, idle=0)
    sampler = CpuSampler(period=0.0, path=stat)
    _stat(stat, user=25, idle=75)
    assert sampler.value() == 0.25
    _stat(stat, user=125, idle=75)  # fully busy since the last sample
    assert sampler.value() == 1.0


def test_missing_proc_stat_is_not_an_error(tmp_path):
    assert _read_proc_stat(tmp_path / "nope") is None
