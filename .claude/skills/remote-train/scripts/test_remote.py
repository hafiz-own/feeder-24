import remote


def test_job_is_private_and_status_and_logs_parse():
    meta = remote.metadata("someone", "baseline-v1", True, ["titanic"], [])
    assert meta["is_private"] and meta["enable_gpu"] and meta["id"] == "someone/baseline-v1"
    assert remote.state('someone/x has status "KernelWorkerStatus.RUNNING"') == "running"
    assert remote.state('someone/x has status "complete"') == "complete"
    assert remote.state("403 Forbidden") is None
    assert remote.tail('[{"data": "a\\n"}, {"data": "b\\n"}]', 1) == "b"
    assert remote.tail("plain\ntext\n", 1) == "text"
