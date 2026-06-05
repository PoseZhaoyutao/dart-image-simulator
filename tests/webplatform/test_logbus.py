from webplatform.logbus import LogBus


def test_publish_then_subscribe_gets_backlog_and_live():
    bus = LogBus()
    bus.publish(1, "line A")
    q = bus.subscribe(1)              # subscriber gets the backlog first
    assert q.get_nowait() == "line A"
    bus.publish(1, "line B")         # then live lines
    assert q.get_nowait() == "line B"


def test_streams_are_isolated_by_experiment():
    bus = LogBus()
    qa = bus.subscribe(1)
    bus.publish(2, "other")
    assert qa.empty()


def test_history_returns_all_lines():
    bus = LogBus()
    bus.publish(7, "x")
    bus.publish(7, "y")
    assert bus.history(7) == ["x", "y"]
