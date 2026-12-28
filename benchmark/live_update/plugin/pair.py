"""Side-by-side TP2 acceptance of one top-level Forward edit in decode graph mode."""

import hashlib
from pathlib import Path

from runner import engine as e
from runner import scenario as s
from runner import witness as w

CANDIDATE = Path(__file__).resolve().with_name("candidate.py")
SHA = hashlib.sha256(CANDIDATE.read_bytes()).hexdigest()
GOAL = s.MODEL_FILE
REPEAT = 3


def send(service, prompt, scores):
    req = dict(
        sampling_params=dict(temperature=0, max_new_tokens=s.N, ignore_eos=True),
        return_logprob=scores,
    )
    if scores:
        req.update(logprob_start_len=-1, token_ids_logprob=[*s.MARKERS, s.CONTROL])
    if e.LANE == "plugin":
        response = service.generate(prompt, **req)
    else:
        response = service.post("/generate", dict(req, text=prompt))
    return w.normalize(response, scores)


def check(service, label, cycle, elapsed, active, extra):
    t = e.CLOCK()
    if e.LANE == "plugin":
        service.flush_cache()
    else:
        service.flush()
    obs = [send(service, q, True) for q in s.PROMPTS]
    plain = send(service, s.PLAIN, False)
    measured = e.stamp(t)
    e.emit(
        "observed_pair",
        state=label,
        cycle=cycle,
        hits=[x["hits"] for x in obs],
        lengths=[x["prompt"] for x in obs],
        first_scores=obs[0]["requested"][0],
    )
    # S1 ranking metadata is intentionally absent on both sides.
    e.need(all(not r["present"] for r in obs + [plain]), "unexpected S1")
    e.need(
        obs[0]["hits"] == 0 and obs[1]["hits"] > 0, "missing controlled prefix reuse"
    )
    e.emit(
        "prefix_control",
        state=label,
        cycle=cycle,
        first=obs[0]["ids"],
        cached=obs[1]["ids"],
    )
    import math

    for r in obs:
        for a, b, c in r["requested"]:
            e.need(all(math.isfinite(k) for k in (a, b, c)), "missing score")
            e.need(
                (a < -10000) == active and (b < -10000) == active and c > -10000,
                "incorrect mask",
            )
    e.emit(
        "pair",
        state=label,
        cycle=cycle,
        active=active,
        wall=elapsed,
        check_s=measured,
        batch=obs,
        plain=plain,
        extra=extra,
    )


def flags():
    args = e.flags()
    i = args.index("--cuda-graph-max-bs-prefill")
    del args[i : i + 2]
    args.append("--disable-prefill-cuda-graph")
    return args


def plugin():
    from sglang_forward_hot_reload import hot_reload_forward, restore_forward

    import sglang as sgl
    from sglang.srt.server_args import prepare_server_args

    t = e.CLOCK()
    model = sgl.Engine(server_args=prepare_server_args(flags()))
    try:
        check(model, "original", 0, e.stamp(t), False, {})
        for n in range(REPEAT):
            t = e.CLOCK()
            reply = hot_reload_forward(model, str(CANDIDATE), sha256=SHA)
            el = e.stamp(t)
            e.need(reply["active"] == SHA, "wrong candidate")
            check(model, "activate", n + 1, el, True, reply)
            t = e.CLOCK()
            reply = restore_forward(model)
            el = e.stamp(t)
            e.need(reply["active"] == "original", ("undo", reply))
            check(model, "undo", n + 1, el, False, reply)
    finally:
        model.shutdown()


def service():
    data = s.versions(e.PKG)
    edit = {GOAL: data[2][GOAL]}
    verify = {GOAL: data[0][GOAL]}
    if e.LANE == "oracle":
        e.install(edit)
    with e.Service() as client:
        client.args = flags()
        t = e.CLOCK()
        client.boot()
        if e.LANE == "oracle":
            check(client, "oracle", 0, e.stamp(t), True, {})
            return
        check(client, "original", 0, e.stamp(t), False, {})
        prior = client.evidence(verify)
        for n in range(REPEAT):
            for action, phase, files in [
                ("activate", "commit", edit),
                ("undo", "rollback", verify),
            ]:
                t = e.CLOCK()
                tx = (
                    client.transact(phase, edit, allow_fallback=False)
                    if phase == "commit"
                    else client.transact(phase)
                )
                elapsed = e.stamp(t)
                e.need(tx["success"] and tx["level"] == "Model Forward", tx)
                e.need(
                    tx["graph_action"]
                    in (
                        ("recapture",)
                        if phase == "commit"
                        else ("restore", "recapture")
                    ),
                    tx,
                )
                after = client.evidence(files)
                e.need(
                    not after["bad_files"] and prior["procs"] == after["procs"],
                    "stale source or replaced workers",
                )
                check(
                    client,
                    action,
                    n + 1,
                    elapsed,
                    phase == "commit",
                    {"action": tx["graph_action"], "ranks": after["procs"]["rank"]},
                )


if __name__ == "__main__":
    s.check_checkpoint(e.MODEL)
    e.emit("start_pair", flags=flags(), candidate=SHA, repetitions=REPEAT)
    plugin() if e.LANE == "plugin" else service()
    e.emit("end_pair")
