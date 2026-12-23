"""Dynamic sampling on synthetic trainer outputs with identifiable rows (port of notebook 04c's tests)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from math_post_training.dynamic_sampling import dynamic_collect, flat_groups, take_groups, track  # noqa: E402

PAD = 0


def stub(group, seed=0):
    """Fake GRPO generate+score: row i of prompt `pid` has prompt tokens 100+pid and completion tokens 1000+10*pid+i%G."""
    rng = np.random.default_rng(seed)
    state = {}

    def generate(inputs):
        b = len(inputs)
        pl, cl = rng.integers(3, 9, size=b // group).repeat(group), rng.integers(2, 12, size=b)
        p, c = pl.max(), cl.max()
        pid, pm = torch.zeros(b, p, dtype=torch.long), torch.zeros(b, p, dtype=torch.long)
        cid, cm = torch.zeros(b, c, dtype=torch.long), torch.zeros(b, c, dtype=torch.long)
        r = []
        for i, x in enumerate(inputs):
            pid[i, p - pl[i] :], pm[i, p - pl[i] :] = 100 + x["pid"], 1
            cid[i, : cl[i]], cm[i, : cl[i]] = 1000 + 10 * x["pid"] + i % group, 1
            r.append(1.0 if x["pattern"][i % group] == "1" else -1.0)
        rt = torch.tensor(r).view(-1, group)
        state["last"] = r
        return {
            "prompt_ids": pid,
            "prompt_mask": pm,
            "completion_ids": cid,
            "completion_mask": cm,
            "num_items_in_batch": cm.sum(),
            "importance_sampling_ratio": torch.ones(b, 1),
            "advantages": ((rt - rt.mean(1, keepdim=True)) / (rt.std(1, keepdim=True) + 1e-4)).view(-1),
            "old_per_token_logps": torch.randn(b, c),
        }

    return generate, lambda: state["last"]


def mk(patterns, group, start=0):
    return [{"pid": start + j, "pattern": p} for j, p in enumerate(patterns) for _ in range(group)]


def rows_ok(out, pids, group, n_mixed=None):
    assert out["completion_ids"].shape[0] == group * len(pids)
    for i in range(out["completion_ids"].shape[0]):
        p = out["prompt_ids"][i][out["prompt_mask"][i].bool()]
        c = out["completion_ids"][i][out["completion_mask"][i].bool()]
        assert len(p) and (p == 100 + pids[i // group]).all()
        assert len(c) and (c == 1000 + 10 * pids[i // group] + i % group).all()
    assert out["prompt_mask"][:, -1].all() and out["completion_mask"][:, 0].all()  # left / right padding
    n = len(pids) if n_mixed is None else n_mixed
    assert out["num_items_in_batch"] == max(1, int(out["completion_mask"][: group * n].sum()))


def test_flat_groups_and_track():
    assert flat_groups([1, 1, -1, 1, -1, -1, -1, -1], 4).tolist() == [False, True]
    f = track(lambda *a, **k: [1.0, -1.0])
    assert f.last is None and f() == [1.0, -1.0] and f.last == [1.0, -1.0]


def test_all_groups_mixed_needs_no_extra_round():
    gen, last = stub(4)
    out, st = dynamic_collect(gen, last, mk(["1000", "0110", "1110", "0001"], 4), lambda i: 1 / 0, 4, 3, PAD)
    assert (st["rounds"], st["mixed"], st["filled"], st["surplus"]) == (1, 4, 0, 0)
    rows_ok(out, [0, 1, 2, 3], 4)


def test_extra_round_replaces_flat_groups():
    gen, last = stub(4)
    out, st = dynamic_collect(
        gen,
        last,
        mk(["1111", "1000", "0000", "0110"], 4),
        lambda i: mk(["1100", "1111", "0101", "1000"], 4, 10),
        4,
        3,
        PAD,
    )
    assert (st["rounds"], st["mixed"], st["surplus"], st["filled"], st["flat_right"], st["flat_wrong"]) == (
        2,
        4,
        1,
        0,
        2,
        1,
    )
    rows_ok(out, [1, 3, 10, 12], 4)


def test_cap_reached_fills_with_zero_advantage_groups():
    gen, last = stub(4)
    draw = lambda i: mk(["1111", "0000", "1111", "0000"], 4, 10 * i)  # noqa: E731
    out, st = dynamic_collect(gen, last, mk(["1111", "0110", "0000", "1111"], 4), draw, 4, 2, PAD)
    assert (st["rounds"], st["mixed"], st["filled"]) == (3, 1, 3)
    rows_ok(out, [1, 0, 2, 3], 4, n_mixed=1)
    adv = out["advantages"].view(-1, 4)
    assert adv[0].abs().sum() > 0 and (adv[1:].abs().sum(1) == 0).all()


def test_filled_groups_get_zero_advantage_even_with_length_penalty():
    gen, last = stub(4)
    gen_len = lambda x: {**gen(x), "advantages": torch.arange(1.0, 17)}  # noqa: E731
    out, st = dynamic_collect(
        gen_len,
        last,
        mk(["1111", "1111", "0000", "1111"], 4),
        lambda i: mk(["0000", "1111", "1111", "0000"], 4, 10 * i),
        4,
        1,
        PAD,
    )
    assert st["mixed"] == 0 and st["filled"] == 4
    assert out["advantages"].abs().sum() == 0 and out["num_items_in_batch"] >= 1


def test_min_rounds_forces_extra_round():
    gen, last = stub(4)
    out, st = dynamic_collect(
        gen,
        last,
        mk(["1000", "0110", "1110", "0001"], 4),
        lambda i: mk(["1000", "0110", "1110", "0001"], 4, 10),
        4,
        3,
        PAD,
        min_rounds=2,
    )
    assert (st["rounds"], st["mixed"], st["surplus"]) == (2, 4, 4)
    rows_ok(out, [0, 1, 2, 3], 4)


def test_group_size_eight():
    gen, last = stub(8)
    out, st = dynamic_collect(
        gen,
        last,
        mk(["11111111", "10000000", "00000000", "01100110"], 8),
        lambda i: mk(["11001100", "11111111", "10101010", "00000000"], 8, 10),
        8,
        3,
        PAD,
    )
    assert (st["rounds"], st["mixed"], st["surplus"], st["filled"], st["flat_right"], st["flat_wrong"]) == (
        2,
        4,
        0,
        0,
        2,
        2,
    )
    assert st["groups"] == 8 and st["tokens_kept"] == int(out["completion_mask"].sum()) < st["tokens_generated"]
    rows_ok(out, [1, 3, 10, 12], 8)


def test_no_mixed_group_at_all():
    gen, last = stub(8)
    out, st = dynamic_collect(
        gen,
        last,
        mk(["11111111", "00000000", "11111111", "00000000"], 8),
        lambda i: mk(["00000000"] * 4, 8, 10 * i),
        8,
        1,
        PAD,
    )
    assert st["mixed"] == 0 and st["filled"] == 4
    assert out["advantages"].abs().sum() == 0 and out["num_items_in_batch"] == 1


def test_unknown_keys_rejected():
    gen, last = stub(4)
    with pytest.raises(KeyError, match="unknown keys"):
        dynamic_collect(
            lambda x: {**gen(x), "tool_mask": torch.ones(16, 1)}, last, mk(["1000"] * 4, 4), None, 4, 0, PAD
        )
    with pytest.raises(KeyError):
        take_groups({"completion_ids": torch.zeros(4, 1), "weird": torch.zeros(4)}, [0], 4)
