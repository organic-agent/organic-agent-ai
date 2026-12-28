"""1층 타일을 받는 대로 만들어도(받기와 겹침 · 동시에) 예전(다 받은 뒤 구간 순서대로 하나씩)과 바이트까지 같다."""
import random
import threading
import time

from PIL import Image

from categorize.service import naming


def _jpegs(tmp_path, n, seed):
    """합성 사진 — 크기 · 방향(EXIF) · 색이 제각각. 실제 사진은 쓰지 않는다."""
    rng = random.Random(seed)
    out = {}
    for j in range(n):
        w, h = rng.choice([(1024, 683), (683, 1024), (800, 800), (1600, 1067), (300, 200)])
        im = Image.new("RGB", (w, h), tuple(rng.randrange(256) for _ in range(3)))
        for _ in range(6):
            x, y = rng.randrange(w), rng.randrange(h)
            im.paste(tuple(rng.randrange(256) for _ in range(3)), (x, y, min(w, x + w // 3), min(h, y + h // 3)))
        exif = Image.Exif()
        exif[0x0112] = rng.choice([1, 3, 6, 8])
        p = tmp_path / f"{j}.jpg"
        im.save(p, format="JPEG", quality=85, exif=exif)
        out[str(j)] = str(p)
    return out


class _Row:
    def __init__(self, pid):
        self.photo_id = pid


class _ShuffledStore:
    """받기 끝 순서를 섞고, 일부 사진은 못 받은 것으로 한다. 다운로드처럼 조금씩 늦게 내놓는다."""

    def __init__(self, files, missing, seed):
        self.files, self.missing, self.rng = files, missing, random.Random(seed)

    def preview_paths(self, gallery, photo_ids):
        return {pid: self.files[pid] for pid in photo_ids if pid in self.files and pid not in self.missing}

    def iter_preview_paths(self, gallery, photo_ids):
        ready = list(self.preview_paths(gallery, photo_ids).items())
        self.rng.shuffle(ready)
        for item in ready:
            time.sleep(self.rng.random() * 0.002)
            yield item


def _old_tiles(store, rows, picks, edge):
    """이 변경 전 코드 — 다 받은 뒤 구간 순서대로 하나씩."""
    paths = store.preview_paths("g", sorted({rows[i].photo_id for p in picks.values() for i in p}))
    out = {}
    for u in picks:
        files = [paths[rows[i].photo_id] for i in picks[u] if rows[i].photo_id in paths]
        if files:
            out[u] = naming._tile(files, u, edge)
    return out


def test_overlapped_tiles_are_byte_identical(tmp_path):
    files = _jpegs(tmp_path, 120, seed=1)
    rows = [_Row(str(j)) for j in range(120)]
    # 구간 40개 — 크기가 1 · 2 · 3 · 그 이상인 구간을 섞어 picks 안 중복(작은 구간)도 생기게
    units, i, rng = [], 0, random.Random(2)
    while i < 120:
        size = rng.choice([1, 2, 3, 4, 5, 8])
        units.append(list(range(i, min(120, i + size))))
        i += size
    picks = {u: [m[int(round(q * (len(m) - 1)))] for q in (0.1, 0.37, 0.63, 0.9)] for u, m in enumerate(units)}
    missing = {"5", "17", "18", "19", "40"}                 # 일부만 빠진 구간 · 통째로 빠진 구간
    for seed in range(15):
        store = _ShuffledStore(files, missing, seed)
        want = _old_tiles(store, rows, picks, 512)
        got, n, _ = naming._build_tiles(store, "g", rows, picks, 512)
        assert set(got) == set(want)
        assert all(got[u] == want[u] for u in want), seed
        picked = sorted({rows[i].photo_id for p in picks.values() for i in p})
        assert n == len(store.preview_paths("g", picked))


def test_tiles_start_before_all_photos_arrive(tmp_path, monkeypatch):
    """첫 타일은 받기가 다 끝나기 전에 만들어지기 시작한다(겹침)."""
    files = _jpegs(tmp_path, 40, seed=3)
    rows = [_Row(str(j)) for j in range(40)]
    picks = {u: list(range(4 * u, 4 * u + 4)) for u in range(10)}
    started: list[float] = []
    lock = threading.Lock()
    real = naming._tile

    def spy(paths, label, edge):
        with lock:
            started.append(time.monotonic())
        return real(paths, label, edge)

    class _SlowStore(_ShuffledStore):
        def iter_preview_paths(self, gallery, photo_ids):
            for pid in photo_ids:                # 구간 순서대로 천천히
                time.sleep(0.01)
                yield pid, self.files[pid]
            self.done = time.monotonic()

    monkeypatch.setattr(naming, "_tile", spy)
    store = _SlowStore(files, set(), 0)
    tiles, _, _ = naming._build_tiles(store, "g", rows, picks, 256)
    assert len(tiles) == 10
    assert min(started) < store.done - 0.2
