from mcp_client.sessions import SessionStore


def test_unknown_session_returns_empty_history():
    store = SessionStore()
    assert store.get_history("nope") == []


def test_save_then_get_returns_saved_history():
    store = SessionStore()
    history = [{"role": "user", "content": "hi"}]
    store.save_history("s1", history)
    assert store.get_history("s1") == history


def test_returned_history_is_a_copy():
    store = SessionStore()
    store.save_history("s1", [{"role": "user", "content": "hi"}])
    fetched = store.get_history("s1")
    fetched.append({"role": "user", "content": "mutated"})
    assert store.get_history("s1") == [{"role": "user", "content": "hi"}]
