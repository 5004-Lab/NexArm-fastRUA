"""Reproducible, versioned commands. All paths are explicit, no actuation or network."""

from __future__ import annotations

import argparse
from pathlib import Path

from .files import DEFAULT, encode, require_new, save


def parser():
    root = argparse.ArgumentParser(prog="weld-rua", description="WELD-001 · 操作经验学习 · 仅离线仿真")
    sub = root.add_subparsers(dest="cmd", required=True)

    def command(name, help, paths=(), *, paths_opt=(), output=True):
        p = sub.add_parser(name, help=help)
        for k in paths:
            p.add_argument("--" + k, type=Path, required=True)
        for k in paths_opt:
            p.add_argument("--" + k, type=Path)
        if output:
            p.add_argument("--out", type=Path, required=True)
        return p

    def device(p):
        p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        p.add_argument("--fraction", type=float, default=0.29, help="CUDA 进程显存比例上限")

    command("plan", "生成配对采集表及轨迹表头")
    command(
        "archive", "现有人工视频索引、二维筛选与图文样本", ["clips", "inventory"], paths_opt=["review"]
    )
    command("markers", "从已标定的单目刚体标记测量轨迹", ["video", "registration"])
    command("import-pairs", "导入已复核人工示范并构建经验图", ["manifest"])
    sim = command("simulate", "生成明确标注的 A/B 仿真配对集")
    sim.add_argument("--seed", type=int, default=42)
    p = command(
        "train", "独立训练或 Fast-RUA 联合微调", ["data"], paths_opt=["base", "init", "captions"]
    )
    device(p)
    p.add_argument("--nf4", action="store_true")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exp-weight", type=float, default=0.15)
    p.add_argument("--action-lr", type=float)
    p.add_argument("--vlm-scale", type=float, default=1.0)
    device(
        command(
            "predict",
            "恢复已选择的权重，导出全部分组的模型参考",
            ["data", "trained"],
            paths_opt=["base"],
        )
    )
    device(
        command(
            "infer",
            "新工件图离线推理，无动作真值输入",
            ["data", "trained", "image", "query"],
            paths_opt=["base"],
        )
    )
    p = command("transfer", "残差 PPO 迁移，固定扰动评估", ["predictions"], paths_opt=["knowledge"])
    p.add_argument("--iterations", type=int, default=240)
    p.add_argument("--seed", type=int, default=81)
    p.add_argument("--skill-weight", type=float, default=1.0)
    p.add_argument("--feedback", choices=["phase", "end", "terminal"], default="phase")
    p = command(
        "publish",
        "生成可审计的三阶段研究快照",
        ["data", "trained", "transfer"],
        paths_opt=["collection", "archive", "baseline"],
    )
    p.add_argument("--compare", type=Path, action="append", default=[])
    p.add_argument("--activate", action="store_true", help="原子切换当前只读工作台快照")
    p = command("demo", "CPU 端到端仿真样例，使用独立轨迹网络")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--iterations", type=int, default=80)
    return root


def simulate(out, seed):
    from .experience.graph import export
    from .experience.pairs import synthetic

    pairs, graphs = export(synthetic(out, seed), out)
    summary = {"kind": "simulation", "seed": seed, "pairs": len(pairs), "episodes": len(graphs)}
    save(out / "manifest.json", summary)
    return summary


def demo(out, epochs, iterations):
    from .experience.pairs import plan
    from .learning.train import predict, train
    from .publish import publish
    from .transfer.ppo import fit

    plan(out / "collection")
    simulate(out / "WLD-SIM-v001", 42)
    data, model, rl = (out / k for k in ("WLD-SIM-v001", "WLD-CNN-v001", "WLD-PPO-v001"))
    for path in (model, rl):
        require_new(path)
    train(data, model, epochs)
    predict(data, model, model / "all.jsonl")
    fit(model / "all.jsonl", rl, iterations)
    return publish(data, model, rl, out / "release", collection=out / "collection")


def run(a):
    mode = a.cmd
    out = a.out.resolve()
    if mode in ("markers", "predict", "infer"):
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        if mode == "publish" and a.activate and out.parent != (DEFAULT / "releases").resolve():
            raise ValueError("仅可激活 09_weld_rua/releases 下的版本")
        require_new(out)
    if mode == "plan":
        from .experience.pairs import plan

        return plan(out)
    if mode == "archive":
        from .experience.archive import ledger, prepare_text

        return {**ledger(a.clips, a.inventory, out, a.review), "caption": prepare_text(a.clips, out)}
    if mode == "markers":
        from .experience.capture import measure_markers

        return {"observations": measure_markers(a.video, a.registration, out)}
    if mode == "import-pairs":
        from .experience.capture import import_pairs
        from .experience.graph import export

        pairs, graphs = export(import_pairs(a.manifest, out), out)
        summary = {"kind": "expert", "pairs": len(pairs), "episodes": len(graphs)}
        save(out / "manifest.json", summary)
        return summary
    if mode == "simulate":
        return simulate(out, a.seed)
    if mode == "train":
        from .learning.train import train

        return train(
            a.data,
            out,
            epochs=a.epochs,
            seed=a.seed,
            device=a.device,
            base=a.base,
            nf4=a.nf4,
            init=a.init,
            fraction=a.fraction,
            captions=a.captions,
            exp_weight=a.exp_weight,
            action_lr=a.action_lr,
            vlm_scale=a.vlm_scale,
        )
    if mode == "predict":
        from .learning.train import predict

        return predict(a.data, a.trained, out, a.base, a.device, a.fraction)
    if mode == "infer":
        from .learning.infer import infer

        return infer(a.data, a.trained, a.image, a.query, out, a.base, a.device, a.fraction)
    if mode == "transfer":
        from .transfer.ppo import fit

        return fit(a.predictions, out, a.iterations, a.seed, a.skill_weight, a.feedback, a.knowledge)
    if mode == "publish":
        from .publish import publish

        return publish(
            a.data,
            a.trained,
            a.transfer,
            out,
            archive=a.archive,
            collection=a.collection,
            baseline=a.baseline,
            compare=a.compare,
            activate=a.activate,
        )
    if mode == "demo":
        return demo(out, a.epochs, a.iterations)
    raise ValueError(mode)


def main():
    print(encode(run(parser().parse_args())), flush=True)


if __name__ == "__main__":
    main()
