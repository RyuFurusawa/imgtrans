"""ProRes を Mac のハードウェアで書き出すための部品 (hw_prores = True のとき)

ソフトウェアの prores_ks より数倍速い。どちらも値がわずかに変わる圧縮なので、
出来上がりの画素の値は prores_ks で書いたものと一致しない。
"""
import functools
import subprocess

# prores_ks に渡す形式と、同じ値を並べ替えただけの、ハードウェアが受け取る形式
_PACKED = {"yuv422p10le": "p210le", "yuv444p10le": "p410le"}


@functools.lru_cache(maxsize=None)
def _refusal(width, height, profile, pix_fmt):
    """この大きさと形式をハードウェアで書けない理由。書けるなら None

    書ける大きさは機種によって違うので、同じ大きさの画を 1 枚書いて確かめる (0.2 秒ほど)。"""
    if width % 2 or height % 2:
        return f"{width}x{height} は幅か高さが奇数で、端の 1 画素が削られる"
    test = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=s={width}x{height}",
         "-frames:v", "1", "-c:v", "prores_videotoolbox", "-profile:v", profile,
         "-pix_fmt", pix_fmt, "-f", "null", "-"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if test.returncode == 0:
        return None
    return (test.stderr.strip().splitlines() or [f"終了コード {test.returncode}"])[0]


def to_hw_prores(cmd, width, height):
    """prores_ks で書く ffmpeg のコマンドを、ハードウェアで書くコマンドに変えて返す。

    YUV にするまでの変換は元のコマンドのまま残し、エンコーダだけを替える。
    ProRes でないときと、ハードウェアで書けないときは、元のコマンドをそのまま返す。"""
    if "prores_ks" not in cmd:
        return cmd
    at = cmd.index("-c:v")
    before, codec = cmd[:at], cmd[at:]
    yuv = codec[codec.index("-pix_fmt") + 1]
    reason = _refusal(width, height, codec[codec.index("-profile:v") + 1], _PACKED[yuv])
    if reason:
        print(f"⚠️ ハードウェアの ProRes が使えないので、prores_ks で書き出します: {reason}")
        return cmd
    if "-vf" in before:
        before[before.index("-vf") + 1] += f",format={yuv}"
    else:
        before += ["-vf", f"format={yuv}"]
    if "-vendor" in codec:      # prores_ks だけにある指定
        at = codec.index("-vendor")
        del codec[at:at + 2]
    swap = {"prores_ks": "prores_videotoolbox", yuv: _PACKED[yuv]}
    return before + [swap.get(c, c) for c in codec]
