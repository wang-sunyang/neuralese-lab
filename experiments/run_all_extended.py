"""
一键运行全部四个扩展实验

运行：python experiments/run_all_extended.py
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = [
    ("对抗性监视", "run_adversarial.py"),
    ("组合性语言强化", "run_compositional.py"),
    ("规模化多智能体", "run_scale.py"),
    ("因果可解释性", "run_causal.py"),
]


def main():
    print("=" * 60)
    print("Emergent Communication Lab — 全部扩展实验")
    print("=" * 60)

    for name, script in EXPERIMENTS:
        print(f"\n{'='*60}")
        print(f"开始实验：{name}")
        print("=" * 60)
        t0 = time.time()
        result = subprocess.run(
            [sys.executable, str(ROOT / "experiments" / script)],
            cwd=str(ROOT),
        )
        elapsed = time.time() - t0
        if result.returncode == 0:
            print(f"\n✓ {name} 完成（{elapsed:.1f}s）")
        else:
            print(f"\n✗ {name} 失败（退出码 {result.returncode}）")
            sys.exit(result.returncode)

    print(f"\n{'='*60}")
    print("全部实验完成！结果保存在 outputs/")
    print("=" * 60)


if __name__ == "__main__":
    main()
