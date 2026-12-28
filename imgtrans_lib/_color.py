"""YUV と RGB の変換に使う係数 (マトリクス)

PyAV (swscale) と OpenCV は、何も指定しないと素材のタグに関係なく BT.601 の係数で RGB に
する。HD 以上の素材はたいてい BT.709 か BT.2020 なので、そのままでは色がずれる。
素材のタグどおりに変換するための表と関数をここに集める。
"""
import cv2
import numpy as np

# ffprobe の color_space: (Kr, Kb, swscale の番号, ffmpeg の scale フィルタでの名前)
MATRICES = {
    "bt709":     (0.2126, 0.0722, 1, "bt709"),
    "bt2020nc":  (0.2627, 0.0593, 9, "bt2020"),
    "smpte170m": (0.299,  0.114,  5, "smpte170m"),
    "bt470bg":   (0.299,  0.114,  5, "bt470"),
    "smpte240m": (0.212,  0.087,  7, "smpte240m"),
}


def _ypbpr_to_rgb(matrix):
    kr, kb = MATRICES[matrix][:2]
    kg = 1 - kr - kb
    return np.array([[1, 0, 2 * (1 - kr)],
                     [1, -2 * (1 - kb) * kb / kg, -2 * (1 - kr) * kr / kg],
                     [1, 2 * (1 - kb), 0]])


def yuv10_to_rgb16(y, cb, cr, matrix, full_range=False):
    """10bit の Y, Cb, Cr (3 枚とも同じ大きさ) → 16bit RGB"""
    m = _ypbpr_to_rgb(matrix).astype(np.float32)
    zero, y_span, c_span = (0, 1023, 1023) if full_range else (64, 876, 896)
    out = np.empty((*y.shape, 3), dtype=np.uint16)
    for top in range(0, y.shape[0], 256):   # 横に長い静止画でもメモリが膨らまないよう、帯に分ける
        s = slice(top, top + 256)
        ypbpr = np.stack([(y[s].astype(np.float32) - zero) / y_span,
                          (cb[s].astype(np.float32) - 512) / c_span,
                          (cr[s].astype(np.float32) - 512) / c_span], axis=-1)
        out[s] = np.clip(ypbpr @ m.T, 0, 1) * 65535 + 0.5
    return out


def redo_bt601_rgb(rgb, matrix):
    """BT.601 の係数で RGB にされた 8bit の画 (OpenCV の復号結果) を、正しい係数の RGB に直す。

    BT.601 で変換したときに 0〜255 からはみ出して切られた分は戻らないので、
    ごく鮮やかな原色にはわずかにずれが残る。"""
    m = _ypbpr_to_rgb(matrix) @ np.linalg.inv(_ypbpr_to_rgb("smpte170m"))
    return cv2.transform(rgb, m)
