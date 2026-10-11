from src.store import MappingStore


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def make_store(ttl=300):
    clock = FakeClock()
    return MappingStore(ttl_seconds=ttl, clock=clock), clock


def test_create_and_get():
    s, _ = make_store()
    sid = s.create_session({"[PERSON_1]": "Jean Dupont"})
    assert s.get_mapping(sid) == {"[PERSON_1]": "Jean Dupont"}


def test_unknown_session_returns_none():
    s, _ = make_store()
    assert s.get_mapping("inconnu") is None


def test_available_before_ttl():
    s, clock = make_store(ttl=300)
    sid = s.create_session({"[EMAIL_1]": "a@b.com"})
    clock.now += 299
    assert s.get_mapping(sid) == {"[EMAIL_1]": "a@b.com"}


def test_expired_returns_none_and_is_deleted():
    s, clock = make_store(ttl=300)
    sid = s.create_session({"[EMAIL_1]": "a@b.com"})
    clock.now += 300
    assert s.get_mapping(sid) is None
    assert len(s) == 0


def test_delete_session():
    s, _ = make_store()
    sid = s.create_session({"[PERSON_1]": "Jean"})
    s.delete_session(sid)
    assert s.get_mapping(sid) is None
    s.delete_session(sid)  # supprimer deux fois ne plante pas


def test_purge_expired():
    s, clock = make_store(ttl=100)
    s.create_session({"[PERSON_1]": "A"})
    s.create_session({"[PERSON_1]": "B"})
    clock.now += 50
    fresh = s.create_session({"[PERSON_1]": "C"})
    clock.now += 60  # les deux premières ont 110 s, la dernière 60 s
    assert s.purge_expired() == 2
    assert len(s) == 1
    assert s.get_mapping(fresh) == {"[PERSON_1]": "C"}


def test_returned_mapping_is_a_copy():
    s, _ = make_store()
    original = {"[PERSON_1]": "Jean Dupont"}
    sid = s.create_session(original)
    original["[PERSON_1]"] = "modifié"
    got = s.get_mapping(sid)
    got["[PERSON_1]"] = "modifié aussi"
    assert s.get_mapping(sid) == {"[PERSON_1]": "Jean Dupont"}


def test_session_ids_unique_and_long():
    s, _ = make_store()
    ids = {s.create_session({}) for _ in range(100)}
    assert len(ids) == 100
    assert all(len(i) >= 20 for i in ids)


def test_repr_does_not_leak():
    s, _ = make_store()
    s.create_session({"[PERSON_1]": "Jean Dupont"})
    assert "Jean" not in repr(s)
    assert "Jean" not in str(s)
