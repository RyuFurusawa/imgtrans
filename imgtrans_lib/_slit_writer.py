"""読み込んだコマからスリットを抜き出し、出力バッファへ書き写す (SlitWriter)

new_transprocess / videos_transprocess の読み込みループから使う。

    writer = SlitWriter(frame_map, wr_arrays, scan_direction, rgb=images)
    for z, frame in ...:              # z の小さい順
        slits += writer.add(z, frame)
    writer.flush()                    # 最後に必ず呼ぶ

時間と空間を入れ替える軌道 (addTrans など) では、1 コマの中の 1 列ずつが数千枚の出力へ
散らばる。1 コマ読むたびに直接書くと、毎回数千の離れた場所を触ることになり、復号より
書き写しの方が重くなる。そこで縦スキャンでは数コマぶんを小さな作業領域にためて、
出力の並び順にまとめて書く。書かれる値は 1 コマずつ書いたときと同じ。
"""
import numpy as np

from ._jit_kernels import (
    _HAS_NUMBA,
    _rgb_columns, _rgb_rows, _scatter_plane, _scatter_rgb,
    _yuv_columns, _yuv_rows,
)


class SlitWriter:
    BLOCK = 8   # まとめて書くコマ数。4K の 4:2:2 で作業領域は最大 270 MB

    def __init__(self, frame_map, wr_arrays, scan_direction, rgb=None, yuv=None,
                 slit_step=1, gap=0):
        """
        frame_map : _build_frame_map() の戻り値 {z: (i_arr, p_arr)}
        wr_arrays : (出力枚, スリット, [参照座標, z])。frame_map を作ったのと同じ配列
        rgb       : 出力バッファ (枚, 高さ, 幅, 3)。add() には RGB の ndarray を渡す
        yuv       : 出力バッファ (Y, Cb, Cr)。4:2:2 なので Cb / Cr の幅は半分。
                    add() には av.VideoFrame を渡す
        gap       : 出力の枚数方向のずれ (複数 fps で区間の途中から書くとき)
        """
        self.frame_map = frame_map
        self.coords = wr_arrays[:, :, 0]
        self.n_slits = wr_arrays.shape[1]
        self.vertical = scan_direction % 2 == 1
        self.rgb = rgb
        self.yuv = yuv
        self.step = slit_step
        self.gap = gap
        self._pending = []      # [(素材, 出力枚, 出力位置, 参照座標), ...]
        self._work = {}

    def add(self, z, frame):
        """z 番のコマを渡す。書き写す (予約した) スリットの数を返す。"""
        entry = self.frame_map.get(z)
        if entry is None:
            return 0
        i, p = entry
        src = frame if self.rgb is not None else _planes(frame)
        limit = src.shape if self.rgb is not None else (frame.height, frame.width)
        x = _in_range(self.coords[i, p], limit[1 if self.vertical else 0])
        i = i + self.gap
        if not _HAS_NUMBA:
            self._copy_numpy(src, i, p, x)
        elif self.vertical:
            self._pending.append((src, i, p, x))
            if len(self._pending) >= self.BLOCK:
                self.flush()
        elif self.rgb is not None:
            _rgb_rows(src, self.step, x, i, p, self.rgb)
        else:
            _yuv_rows(*src, self.step, x, i, p, *self.yuv, True)
        return len(i)

    def flush(self):
        """ためているコマを書き出す。"""
        if not self._pending:
            return
        pending, self._pending = self._pending, []
        i = np.concatenate([q[1] for q in pending]).astype(np.int64)
        p = np.concatenate([q[2] for q in pending]).astype(np.int64)
        x = np.concatenate([q[3] for q in pending]).astype(np.int64)
        e = np.repeat(np.arange(len(pending)), [len(q[1]) for q in pending])

        order = np.argsort(i * self.n_slits + p, kind="stable")
        i, p, x, e = i[order], p[order], x[order], e[order]
        x0 = int(x.min()) & ~1
        x1 = int(x.max()) + 1

        if self.rgb is not None:
            ring = self._workspace("rgb", (len(pending), self.rgb.shape[1], x1 - x0, 3),
                                   self.rgb.dtype)
            for k, (img, *_) in enumerate(pending):
                _rgb_columns(img, self.step, x0, x1, ring[k])
            _scatter_rgb(ring, e, x - x0, i, p, self.rgb)
            return

        img_y, img_cb, img_cr = self.yuv
        rows = img_y.shape[1]
        ry = self._workspace("y", (len(pending), rows, x1 - x0))
        rb, rr = (self._workspace(c, (len(pending), rows, (x1 + 1) // 2 - x0 // 2))
                  for c in ("cb", "cr"))
        for k, (planes, *_) in enumerate(pending):
            _yuv_columns(*planes, self.step, x0, x1, ry[k], rb[k], rr[k])
        _scatter_plane(ry, e, x - x0, i, p, img_y)

        # 4:2:2 の色差は隣り合う 2 スリットで 1 つ。1 コマずつ書くときと同じく、
        # 後のコマ (同じコマなら右のスリット) の値を残す
        keep = _last_of_pair(i, p, e)
        i, p, x, e = i[keep], p[keep] // 2, x[keep] // 2 - x0 // 2, e[keep]
        _scatter_plane(rb, e, x, i, p, img_cb)
        _scatter_plane(rr, e, x, i, p, img_cr)

    def _workspace(self, name, shape, dtype=np.uint16):
        """作業領域。毎回確保し直すとページの割り当てが重いので使い回す。"""
        n = int(np.prod(shape))
        buf = self._work.get(name)
        if buf is None or buf.size < n:
            buf = self._work[name] = np.empty(n, dtype=dtype)
        return buf[:n].reshape(shape)

    def _copy_numpy(self, src, i, p, x):
        """Numba が無いときの書き写し。"""
        st = self.step
        if self.rgb is not None:
            if self.vertical:
                rows = np.arange(self.rgb.shape[1]) * st
                for k in range(len(i)):
                    self.rgb[i[k], :, p[k]] = src[rows, x[k]]
            else:
                self.rgb[i, p] = src[x][:, np.arange(self.rgb.shape[2]) * st]
            return
        y, cb, cr, c420 = src
        img_y, img_cb, img_cr = self.yuv
        if self.vertical:
            rows = np.arange(img_y.shape[1]) * st
            a, b = _chroma_rows(rows, cb.shape[0], c420)
            for k in range(len(i)):
                img_y[i[k], :, p[k]] = y[rows, x[k]]
                for out, c in ((img_cb, cb), (img_cr, cr)):
                    out[i[k], :, p[k] // 2] = _blend(c[a, x[k] // 2], c[b, x[k] // 2])
        else:
            a, b = _chroma_rows(x, cb.shape[0], c420)
            cols = np.arange(img_cb.shape[2]) * st
            img_y[i, p] = y[x][:, np.arange(img_y.shape[2]) * st]
            for out, c in ((img_cb, cb), (img_cr, cr)):
                out[i, p] = _blend(c[a][:, cols], c[b][:, cols])


def _planes(frame):
    """av.VideoFrame → (Y, Cb, Cr, 色差が縦も半分か)。10bit 4:2:0 / 4:2:2 はそのまま読む"""
    c420 = frame.format.name == "yuv420p10le" and frame.height % 2 == 0
    if not c420 and frame.format.name != "yuv422p10le":
        frame = frame.reformat(format="yuv422p10le")
    y, cb, cr = (np.frombuffer(pl, dtype=np.uint16).reshape(pl.height, pl.line_size // 2)
                 for pl in frame.planes[:3])
    return y, cb, cr, c420


def _in_range(x, size):
    """参照座標を画面の中に収める。負の値は従来どおり右端 (下端) から数える"""
    if x.min() < 0 or x.max() >= size:
        x = np.clip(np.where(x < 0, x + size, x), 0, size - 1)
    return x


def _last_of_pair(i, p, e):
    """(i, p) の順に並んだスリットのうち、色差を共有する 2 本から後に書く方を選ぶ"""
    keep = np.ones(len(i), dtype=bool)
    pair = (i[1:] == i[:-1]) & (p[1:] // 2 == p[:-1] // 2)
    left_is_later = e[:-1] > e[1:]
    keep[1:][pair & left_is_later] = False
    keep[:-1][pair & ~left_is_later] = False
    return keep


def _chroma_rows(v, n, c420):
    """_jit_kernels._chroma_pair の NumPy 版"""
    if not c420:
        return v, v
    k = v // 2
    return k, np.clip(np.where(v % 2 == 1, k + 1, k - 1), 0, n - 1)


def _blend(near, far):
    return ((3 * near.astype(np.uint32) + far + 2) >> 2).astype(np.uint16)
