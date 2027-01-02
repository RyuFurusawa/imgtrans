"""ProRes と H.265 を Mac のハードウェアで書き出すための部品 (hw_prores / hw_h265 = True のとき)

ソフトウェアの prores_ks / libx265 より数倍速い。どれも値がわずかに変わる圧縮なので、
出来上がりの画素の値は、ソフトウェアで書いたものと一致しない。
"""
import functools
import subprocess

# ソフトウェアに渡す形式と、同じ値を並べ替えただけの、ハードウェアが受け取る形式
_PACKED = {"yuv420p10le": "p010le", "yuv422p10le": "p210le", "yuv444p10le": "p410le"}
_HEVC_PROFILE = {"yuv420p10le": "main10", "yuv422p10le": "main42210"}


@functools.lru_cache(maxsize=None)
def _refusal(width, height, codec, in_opts=()):
    """この大きさと設定をハードウェアで書けない理由。書けるなら None

    書ける大きさは機種によって違うので、同じ大きさの画を 1 枚書いて確かめる (0.2 秒ほど)。"""
    if width % 2 or height % 2:
        return f"{width}x{height} は幅か高さが奇数で、端の 1 画素が削られる"
    test = subprocess.run(
        ["ffmpeg", "-v", "error", *in_opts, "-f", "lavfi", "-i", f"color=s={width}x{height}",
         "-frames:v", "1", *codec, "-f", "null", "-"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if test.returncode == 0:
        return None
    return (test.stderr.strip().splitlines() or [f"終了コード {test.returncode}"])[0]


def _hold_yuv(before, yuv):
    """エンコーダの手前で、ソフトウェアに渡すときと同じ形式にしておく。残りは並べ替えだけになる。"""
    if "-vf" in before:
        before[before.index("-vf") + 1] += f",format={yuv}"
    else:
        before += ["-vf", f"format={yuv}"]


def to_hw_prores(cmd, width, height):
    """prores_ks で書く ffmpeg のコマンドを、ハードウェアで書くコマンドに変えて返す。

    YUV にするまでの変換は元のコマンドのまま残し、エンコーダだけを替える。
    ProRes でないときと、ハードウェアで書けないときは、元のコマンドをそのまま返す。"""
    if "prores_ks" not in cmd:
        return cmd
    at = cmd.index("-c:v")
    before, codec = cmd[:at], cmd[at:]
    yuv = codec[codec.index("-pix_fmt") + 1]
    hw = ("-c:v", "prores_videotoolbox", "-pix_fmt", _PACKED[yuv],
          "-profile:v", codec[codec.index("-profile:v") + 1])
    reason = _refusal(width, height, hw)
    if reason:
        print(f"⚠️ ハードウェアの ProRes が使えないので、prores_ks で書き出します: {reason}")
        return cmd
    _hold_yuv(before, yuv)
    if "-vendor" in codec:      # prores_ks だけにある指定
        at = codec.index("-vendor")
        del codec[at:at + 2]
    swap = {"prores_ks": "prores_videotoolbox", yuv: _PACKED[yuv]}
    return before + [swap.get(c, c) for c in codec]


def to_hw_h265(cmd, width, height, quality, legacy_color):
    """libx265 で書く ffmpeg のコマンドを、ハードウェアで書くコマンドに変えて返す。

    quality は画質 (1〜100)。YUV にするまでの変換と色のタグは元のコマンドのまま残す。
    H.265 でないときと、ハードウェアで書けないときは、元のコマンドをそのまま返す。"""
    if "libx265" not in cmd:
        return cmd
    at = cmd.index("-c:v")
    before, codec = cmd[:at], cmd[at:]
    yuv = codec[codec.index("-pix_fmt") + 1]
    at = codec.index("-x265-params")
    params = dict(p.split("=") for p in codec[at + 1].split(":"))
    # PQ に付く HDR10 の明るさの情報。ffmpeg 9 より前はこの指定が無く、下の確認で libx265 に戻る
    light = ()
    if "master-display" in params:
        light = ("-mastering_display", params["master-display"], "-content_light", params["max-cll"])
    hw = ("-c:v", "hevc_videotoolbox", "-pix_fmt", _PACKED[yuv], "-profile:v", _HEVC_PROFILE[yuv],
          "-q:v", str(quality), "-g", "250", "-tag:v", "hvc1")    # -g は libx265 の既定と同じ
    if legacy_color:
        reason = "legacy_color のコマンドは色のタグを libx265 の指定だけで付けている"
    else:
        reason = _refusal(width, height, hw, light)
    if reason:
        print(f"⚠️ ハードウェアの H.265 が使えないので、libx265 で書き出します: {reason}")
        return cmd
    _hold_yuv(before, yuv)
    at_input = before.index("-i")
    before[at_input:at_input] = light
    return before + list(hw) + codec[at + 2:]
