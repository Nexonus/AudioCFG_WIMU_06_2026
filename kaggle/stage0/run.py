import subprocess
import sys
from pathlib import Path

COMMIT = "__COMMIT__"
CONFIG = "configs/stage0.yaml"
GUIDANCE = ["7"]
REPO = "https://github.com/Nexonus/AudioCFG_WIMU_06_2026"
WORK = Path("/kaggle/working")
SRC = WORK / "AudioCFG"
OUT = WORK / "stage0"


def sh(*cmd, cwd=SRC):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, cwd=cwd)


sh("git", "clone", "-q", REPO, SRC, cwd=WORK)
sh("git", "checkout", "-q", COMMIT)
sh(sys.executable, "-m", "pip", "install", "-q", "-e", f"{SRC}[models]")

sao = next(Path("/kaggle/input").rglob("model_index.json")).parent
verify = "from audiocfg.models.weights import verify_dir; verify_dir(r'{}', '{}')"
sh(sys.executable, "-c", verify.format(sao, "configs/sao_sha256.json"))

guidance = [arg for g in GUIDANCE for arg in ("--guidance", g)]
sh("audiocfg", "stage0", "--config", CONFIG, "--model", sao, "--out", OUT, *guidance)
sh("rm", "-rf", SRC, cwd=WORK)
