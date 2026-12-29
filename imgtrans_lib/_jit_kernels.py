"""Numba JIT 高速ピクセルコピー (利用可能時のみ)

スリットスキャンのピクセル単位コピーループを Numba で最適化する。
Numba 不在時は通常 Python 関数として動作する (パフォーマンスは落ちる)。

レンダリング本体は _slit_writer.SlitWriter から、このファイルの後半にある並列の関数を使う。
前半の _process_frame_*_jit は以前からの公開名で、互換のために残している。
"""
import os

# ===== Numba JIT 高速ピクセルコピー (利用可能時のみ) =====
# 並列実行を始めるときに OpenMP が出す内部向けの案内 (omp_set_nested ...) を止める
os.environ.setdefault("KMP_WARNINGS", "0")
try:
    from numba import njit, prange
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False
    prange = range
    # Numba未対応時: デコレータを無効化するダミー
    def njit(*args, **kwargs):
        def _wrapper(fn):
            return fn
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return _wrapper

@njit(cache=True)
def _process_frame_vertical_jit(img, i_arr, p_arr, src_x_arr, images, gap):
    """縦スキャン: images[i+gap, :, p] = img[:, src_x] を高速実行"""
    h = img.shape[0]
    n = len(i_arr)
    c = img.shape[2] if img.ndim == 3 else 0
    if c > 0:
        for k in range(n):
            di = i_arr[k] + gap
            pv = p_arr[k]
            sx = src_x_arr[k]
            for row in range(h):
                for ch in range(c):
                    images[di, row, pv, ch] = img[row, sx, ch]
    else:
        for k in range(n):
            di = i_arr[k] + gap
            pv = p_arr[k]
            sx = src_x_arr[k]
            for row in range(h):
                images[di, row, pv] = img[row, sx]

@njit(cache=True)
def _process_frame_horizontal_jit(img, i_arr, p_arr, src_y_arr, images, gap):
    """横スキャン: images[i+gap, p, :] = img[src_y, :] を高速実行"""
    w = img.shape[1]
    n = len(i_arr)
    c = img.shape[2] if img.ndim == 3 else 0
    if c > 0:
        for k in range(n):
            di = i_arr[k] + gap
            pv = p_arr[k]
            sy = src_y_arr[k]
            for col in range(w):
                for ch in range(c):
                    images[di, pv, col, ch] = img[sy, col, ch]
    else:
        for k in range(n):
            di = i_arr[k] + gap
            pv = p_arr[k]
            sy = src_y_arr[k]
            for col in range(w):
                images[di, pv, col] = img[sy, col]

# ======================================================================
# 並列の書き写し (_slit_writer.SlitWriter が使う)
#
# 行を _NB 個の帯に分けて並列に処理する。帯の中では行を外側のループにする
# (列ごとに縦へ書くと、1 画素ごとに別のキャッシュ行を触ることになり十倍以上遅い)。
#
# YUV は 10bit 4:2:2 / 4:2:0 の 3 プレーンを受け取る。c420 が真のときは色差が縦も
# 半分なので、使う場所だけを (3*近い行 + 遠い行 + 2) >> 2 で補間する。これは PyAV の
# reformat("yuv422p10le") (swscale bilinear) と 1 の狂いもなく同じ値になる。
# フレーム全面を reformat すると 4K で 1 コマ 11 ms かかり、復号 (3 ms) より重い。
# ======================================================================
_NB = 48


@njit(cache=True, inline="always")
def _chroma_pair(v, n):
    """4:2:0 で、表示の v 行目が参照する色差の行 (近い行, 遠い行)。n は色差の行数"""
    k = v // 2
    o = k + 1 if v % 2 else k - 1
    if o < 0:
        o = 0
    elif o > n - 1:
        o = n - 1
    return k, o


@njit(cache=True, parallel=True, nogil=True)
def _yuv_columns(y, cb, cr, c420, step, x0, x1, ry, rb, rr):
    """縦スキャン: 1 コマの列 x0..x1 を作業領域へ写す。色差は半幅のまま (x0 は偶数)"""
    L = ry.shape[0]
    nc = cb.shape[0]
    q0 = x0 // 2
    q1 = (x1 + 1) // 2
    for b in prange(_NB):
        for row in range(L * b // _NB, L * (b + 1) // _NB):
            s = row * step
            for x in range(x0, x1):
                ry[row, x - x0] = y[s, x]
            if c420:
                k, o = _chroma_pair(s, nc)
                for q in range(q0, q1):
                    rb[row, q - q0] = (3 * cb[k, q] + cb[o, q] + 2) >> 2
                for q in range(q0, q1):
                    rr[row, q - q0] = (3 * cr[k, q] + cr[o, q] + 2) >> 2
            else:
                for q in range(q0, q1):
                    rb[row, q - q0] = cb[s, q]
                for q in range(q0, q1):
                    rr[row, q - q0] = cr[s, q]


@njit(cache=True, parallel=True, nogil=True)
def _yuv_columns_rot(y, cb, cr, c420, step, x0, x1, ry, rb, rr):
    """_yuv_columns の回転メタデータ (90/270 度) つき素材用。

    y, cb, cr は np.rot90 で表示の向きにしたビュー。表示の 1 列は素材の 1 行なので、
    素材の行に沿って読む。色差は表示の列ごとに 1 本ずつあり、列の中では 2 画素で共有する。"""
    L = ry.shape[0]
    nc = cb.shape[1]
    for b in prange(_NB):
        r0 = L * b // _NB
        r1 = L * (b + 1) // _NB
        for x in range(x0, x1):
            k = o = x
            if c420:
                k, o = _chroma_pair(x, nc)
            for row in range(r0, r1):
                s = row * step
                ry[row, x - x0] = y[s, x]
                rb[row, x - x0] = (3 * cb[s // 2, k] + cb[s // 2, o] + 2) >> 2
                rr[row, x - x0] = (3 * cr[s // 2, k] + cr[s // 2, o] + 2) >> 2


@njit(cache=True, parallel=True, nogil=True)
def _rgb_columns(img, step, x0, x1, ring):
    """縦スキャン: RGB 1 コマの列 x0..x1 を作業領域へ写す"""
    L = ring.shape[0]
    for b in prange(_NB):
        for row in range(L * b // _NB, L * (b + 1) // _NB):
            s = row * step
            for x in range(x0, x1):
                for ch in range(3):
                    ring[row, x - x0, ch] = img[s, x, ch]


@njit(cache=True, parallel=True, nogil=True)
def _scatter_plane(ring, e, x, i, p, out):
    """作業領域 ring[e, 行, x] → 出力 out[i, 行, p]。(i, p) の順に並べて渡すと速い"""
    L = out.shape[1]
    n = len(e)
    for b in prange(_NB):
        for row in range(L * b // _NB, L * (b + 1) // _NB):
            for k in range(n):
                out[i[k], row, p[k]] = ring[e[k], row, x[k]]


@njit(cache=True, parallel=True, nogil=True)
def _scatter_mean(ring, e, x, i, p, out):
    """_scatter_plane と同じ場所へ、すでに書いてある値との平均を書く"""
    L = out.shape[1]
    n = len(e)
    for b in prange(_NB):
        for row in range(L * b // _NB, L * (b + 1) // _NB):
            for k in range(n):
                out[i[k], row, p[k]] = (out[i[k], row, p[k]] + ring[e[k], row, x[k]] + 1) >> 1


@njit(cache=True, parallel=True, nogil=True)
def _scatter_rgb(ring, e, x, i, p, out):
    """_scatter_plane の RGB 版"""
    L = out.shape[1]
    n = len(e)
    for b in prange(_NB):
        for row in range(L * b // _NB, L * (b + 1) // _NB):
            for k in range(n):
                for ch in range(3):
                    out[i[k], row, p[k], ch] = ring[e[k], row, x[k], ch]


@njit(cache=True, parallel=True, nogil=True)
def _yuv_rows(y, cb, cr, c420, step, sy, i, p, img_y, img_cb, img_cr, half):
    """横スキャン: 素材の行 sy[k] を出力 (i[k], p[k]) へ写す。half: 出力の色差が半幅か"""
    w = img_y.shape[2]
    wc = img_cb.shape[2]
    nc = cb.shape[0]
    for k in prange(len(i)):
        s = sy[k]
        for c in range(w):
            img_y[i[k], p[k], c] = y[s, c * step]
        a = o = s
        if c420:
            a, o = _chroma_pair(s, nc)
        if half:
            for q in range(wc):
                img_cb[i[k], p[k], q] = (3 * cb[a, q * step] + cb[o, q * step] + 2) >> 2
            for q in range(wc):
                img_cr[i[k], p[k], q] = (3 * cr[a, q * step] + cr[o, q * step] + 2) >> 2
        else:
            for c in range(wc):
                q = c * step // 2
                img_cb[i[k], p[k], c] = (3 * cb[a, q] + cb[o, q] + 2) >> 2
                img_cr[i[k], p[k], c] = (3 * cr[a, q] + cr[o, q] + 2) >> 2


@njit(cache=True, parallel=True, nogil=True)
def _yuv_rows_rot(y, cb, cr, c420, step, sy, i, p, img_y, img_cb, img_cr, half):
    """_yuv_rows の回転メタデータ (90/270 度) つき素材用。

    表示の 1 行は素材の 1 列。色差は行の中で 1 画素ずつあるので、出力が半幅なら
    隣り合う 2 画素を平均する。"""
    w = img_y.shape[2]
    wc = img_cb.shape[2]
    nc = cb.shape[1]
    for k in prange(len(i)):
        s = sy[k]
        for c in range(w):
            img_y[i[k], p[k], c] = y[s, c * step]
        for src, out in ((cb, img_cb), (cr, img_cr)):
            for q in range(wc):
                total = 0
                for c in ((2 * q, min(2 * q + 1, w - 1)) if half else (q, q)):
                    a = o = c * step
                    if c420:
                        a, o = _chroma_pair(c * step, nc)
                    total += (3 * src[s // 2, a] + src[s // 2, o] + 2) >> 2
                out[i[k], p[k], q] = (total + 1) >> 1


@njit(cache=True, parallel=True, nogil=True)
def _fill_empty(plane, lost, vertical, value):
    """lost[出力枚, スリット] が True のスリットのうち、0 のままの画素を value にする"""
    for i in prange(plane.shape[0]):
        if not lost[i].any():
            continue
        for row in range(plane.shape[1]):
            if not vertical and not lost[i, row]:
                continue
            for col in range(plane.shape[2]):
                if plane[i, row, col] == 0 and (not vertical or lost[i, col]):
                    plane[i, row, col] = value


@njit(cache=True, parallel=True, nogil=True)
def _rgb_rows(img, step, sy, i, p, images):
    """横スキャン: RGB の行 sy[k] を出力 (i[k], p[k]) へ写す"""
    w = images.shape[2]
    for k in prange(len(i)):
        for c in range(w):
            for ch in range(3):
                images[i[k], p[k], c, ch] = img[sy[k], c * step, ch]


if _HAS_NUMBA:
    print("Numba JIT: enabled (高速レンダリング)")
else:
    print("Numba JIT: disabled (NumPy互換性問題 - pip install 'numpy<2.1' で有効化可能)")
