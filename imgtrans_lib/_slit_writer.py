"""読み込んだコマからスリットを抜き出し、出力バッファへ書き写す (SlitWriter)

new_transprocess / videos_transprocess の読み込みループから使う。

    writer = SlitWriter(frame_map, wr_arrays, scan_direction, rgb=images)
    for z, frame in ...:              # z の小さい順
        slits += writer.add(z, frame)
    writer.finish()                   # 最後に必ず呼ぶ

時間と空間を入れ替える軌道 (addTrans など) では、1 コマの中の 1 列ずつが数千枚の出力へ
散らばる。1 コマ読むたびに直接書くと、毎回数千の離れた場所を触ることになり、復号より
書き写しの方が重くなる。そこで縦スキャンでは数コマぶんを小さな作業領域にためて、
出力の並び順にまとめて書く。書かれる値は 1 コマずつ書いたときと同じ。
"""
from functools import partial

import numpy as np

from ._jit_kernels import (
    _HAS_NUMBA,
    _fill_empty, _rgb_columns, _rgb_rows, _scatter_mean, _scatter_plane, _scatter_rgb,
    _yuv_columns, _yuv_columns_rot, _yuv_rows, _yuv_rows_rot,
)


class SlitWriter:
    BLOCK = 8   # まとめて書くコマ数。4K の 4:2:2 で作業領域は最大 270 MB

    def __init__(self, frame_map, wr_arrays, scan_direction, rgb=None, yuv=None,
                 slit_step=1, gap=0, rotation=0, mean_chroma=False):
        """
        frame_map : _build_frame_map() の戻り値 {z: (i_arr, p_arr)}
        wr_arrays : (出力枚, スリット, [参照座標, z])。frame_map を作ったのと同じ配列
        rgb       : 出力バッファ (枚, 高さ, 幅, 3)。add() には向きを直した RGB の ndarray を渡す
        yuv       : 出力バッファ (Y, Cb, Cr)。Cb / Cr の幅は Y の半分 (4:2:2) か、同じ (4:4:4)。
                    add() には av.VideoFrame を渡す
        gap       : 出力の枚数方向のずれ (複数 fps で区間の途中から書くとき)
        rotation  : 素材の回転メタデータ (度)。yuv のときだけ使う
        mean_chroma : 縦スキャンの 4:2:2 では隣り合う 2 スリットが 1 つの色差を分け合う。
                    True なら 2 本の平均、False なら後に書いた方の値にする
        """
        self.frame_map = frame_map
        self.coords = wr_arrays[:, :, 0]
        self.n_slits = wr_arrays.shape[1]
        self.vertical = scan_direction % 2 == 1
        self.rgb = rgb
        self.yuv = yuv
        self.step = slit_step
        self.gap = gap
        self.turns = int(rotation / 90) % 4     # 反時計回りに 90 度を何回か
        self.half = yuv is not None and yuv[1].shape[2] != yuv[0].shape[2]
        self._written = None    # mean_chroma 用: 色差を 1 度書いた場所
        if mean_chroma and self.half and self.vertical:
            self._written = np.zeros(yuv[1].shape[0] * yuv[1].shape[2], dtype=bool)
        self._pending = []      # [(素材, 出力枚, 出力位置, 参照座標), ...]
        self._work = {}

    def add(self, z, frame):
        """z 番のコマを渡す。書き写す (予約した) スリットの数を返す。"""
        entry = self.frame_map.get(z)
        if entry is None:
            return 0
        i, p = entry
        src = frame if self.rgb is not None else _planes(frame, self.turns)
        height, width = (frame if self.rgb is not None else src[0]).shape[:2]
        x = _in_range(self.coords[i, p], width if self.vertical else height)
        i = i + self.gap
        if self.vertical:
            self._pending.append((src, i, p, x))
            if len(self._pending) >= self.BLOCK:
                self.flush()
        elif not _HAS_NUMBA:
            self._rows_numpy(src, i, p, x)
        elif self.rgb is not None:
            _rgb_rows(src, self.step, x, i, p, self.rgb)
        else:
            rows = _yuv_rows_rot if self.turns % 2 else _yuv_rows
            rows(*src, self.step, x, i, p, *self.yuv, self.half)
        return len(i)

    def finish(self, missing=()):
        """ためているコマを書き出す。

        missing : 読み込めなかったコマの番号。YUV のバッファは 0 のままだと緑になるので、
                  そのスリットを黒にする (RGB は 0 が黒なので何もしない)"""
        self.flush()
        if self.yuv is None or not missing:
            return
        # 1 コマずつ塗ると、そのたびに出力の全部の枚数を触って遅い。先に場所を集めて 1 度に塗る
        lost = np.zeros((self.yuv[0].shape[0], self.n_slits), dtype=bool)
        for z in missing:
            i, p = self.frame_map[z]
            lost[i + self.gap, p] = True
        fill = _fill_empty if _HAS_NUMBA else _fill_empty_numpy
        fill(self.yuv[0], lost, self.vertical, 64)
        if self.vertical and self.half:     # 色差は隣り合う 2 スリットで 1 つ
            i, p = np.nonzero(lost)
            lost = np.zeros((lost.shape[0], self.yuv[1].shape[2]), dtype=bool)
            lost[i, p // 2] = True
        for plane in self.yuv[1:]:          # 隣のスリットが書いた色差は残る
            fill(plane, lost, self.vertical, 512)

    def flush(self):
        """縦スキャンでためているコマを、出力バッファへ書く。"""
        if not self._pending:
            return
        pending, self._pending = self._pending, []
        i, p, x = (np.concatenate([q[k] for q in pending]).astype(np.int64) for k in (1, 2, 3))
        e = np.repeat(np.arange(len(pending)), [len(q[1]) for q in pending])
        order = np.argsort(i * self.n_slits + p, kind="stable")
        i, p, x, e = i[order], p[order], x[order], e[order]
        x0 = int(x.min()) & ~1
        x1 = int(x.max()) + 1

        if self.rgb is not None:
            read, scatter = (_rgb_columns, _scatter_rgb) if _HAS_NUMBA else \
                (_rgb_columns_numpy, _scatter_numpy)
            ring = self._workspace("rgb", (len(pending), self.rgb.shape[1], x1 - x0, 3),
                                   self.rgb.dtype)
            for k, (img, *_) in enumerate(pending):
                read(img, self.step, x0, x1, ring[k])
            scatter(ring, e, x - x0, i, p, self.rgb)
            return

        # 作業領域の色差は、素材と同じく横が半分。ただし 90/270 度回っている素材では、
        # 表示の横方向が素材の縦方向になるので、1 列に 1 つある
        turned = self.turns % 2 == 1
        cx = x - x0 if turned else x // 2 - x0 // 2
        chroma_width = x1 - x0 if turned else (x1 + 1) // 2 - x0 // 2
        if _HAS_NUMBA:
            read = _yuv_columns_rot if turned else _yuv_columns
            scatter, mean = _scatter_plane, _scatter_mean
        else:
            read = partial(_yuv_columns_numpy, turned)
            scatter, mean = _scatter_numpy, _scatter_mean_numpy

        img_y, img_cb, img_cr = self.yuv
        rows = img_y.shape[1]
        ry = self._workspace("y", (len(pending), rows, x1 - x0))
        rb, rr = (self._workspace(c, (len(pending), rows, chroma_width)) for c in ("cb", "cr"))
        for k, (planes, *_) in enumerate(pending):
            read(*planes, self.step, x0, x1, ry[k], rb[k], rr[k])
        scatter(ry, e, x - x0, i, p, img_y)

        # 色差: 4:4:4 ならスリットごとに 1 つ。4:2:2 なら隣り合う 2 スリットで 1 つ
        if not self.half:
            q, writes = p, [(slice(None), scatter)]
        elif self._written is None:
            q, writes = p // 2, [(_last_of_pair(i, p, e), scatter)]
        else:
            q = p // 2
            place = i * img_cb.shape[2] + q
            second = self._written[place]
            second[1:] |= place[1:] == place[:-1]
            self._written[place] = True
            writes = [(~second, scatter), (second, mean)]
        for sel, put in writes:
            for ring, out in ((rb, img_cb), (rr, img_cr)):
                put(ring, e[sel], cx[sel], i[sel], q[sel], out)

    def _workspace(self, name, shape, dtype=np.uint16):
        """作業領域。毎回確保し直すとページの割り当てが重いので使い回す。"""
        n = int(np.prod(shape))
        buf = self._work.get(name)
        if buf is None or buf.size < n:
            buf = self._work[name] = np.empty(n, dtype=dtype)
        return buf[:n].reshape(shape)

    def _rows_numpy(self, src, i, p, y):
        """Numba が無いときの、横スキャンの書き写し。"""
        if self.rgb is not None:
            self.rgb[i, p] = src[y][:, np.arange(self.rgb.shape[2]) * self.step]
            return
        luma, cb, cr, c420 = src
        img_y, img_cb, img_cr = self.yuv
        w, wc = img_y.shape[2], img_cb.shape[2]
        cols = np.arange(w) * self.step
        img_y[i, p] = luma[y][:, cols]
        for c, out in ((cb, img_cb), (cr, img_cr)):
            if self.turns % 2 == 0:
                out[i, p] = _chroma_numpy(c, y, cols[:wc] * 2 if self.half else cols, c420, False)
                continue
            value = _chroma_numpy(c, y, cols, c420, True)
            if self.half:
                value = _mean(value[:, ::2], value[:, np.minimum(np.arange(wc) * 2 + 1, w - 1)])
            out[i, p] = value


def _planes(frame, turns=0):
    """av.VideoFrame → (Y, Cb, Cr, 色差が素材の縦方向にも半分か)

    10bit 4:2:0 / 4:2:2 はコピーせずそのまま読む。turns が 0 でなければ、
    画素を動かさずに、表示の向きで見えるビューにする。"""
    c420 = frame.format.name == "yuv420p10le" and frame.height % 2 == 0
    if not c420 and frame.format.name != "yuv422p10le":
        frame = frame.reformat(format="yuv422p10le")
    y, cb, cr = (np.frombuffer(pl, dtype=np.uint16).reshape(pl.height, pl.line_size // 2)
                 for pl in frame.planes[:3])
    half = (frame.width + 1) // 2
    y, cb, cr = y[:, :frame.width], cb[:, :half], cr[:, :half]
    if turns:
        y, cb, cr = (np.rot90(a, turns) for a in (y, cb, cr))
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


# ---- Numba が無いときの代わり (_jit_kernels の対応する関数と同じ値になる) ----

def _mean(a, b):
    return ((a.astype(np.uint32) + b + 1) >> 1).astype(np.uint16)


def _chroma_numpy(c, rows, cols, c420, turned):
    """表示の rows 行 × cols 列の色差。turned: 90/270 度回っている素材か"""
    along, across, axis = (cols, rows // 2, 1) if turned else (rows, cols // 2, 0)
    near = far = along
    if c420:
        near = along // 2
        far = np.clip(np.where(along % 2 == 1, near + 1, near - 1), 0, c.shape[axis] - 1)
    a, b = (c[np.ix_(across, v)] if turned else c[np.ix_(v, across)] for v in (near, far))
    return ((3 * a.astype(np.uint32) + b + 2) >> 2).astype(np.uint16)


def _rgb_columns_numpy(img, step, x0, x1, ring):
    ring[:] = img[np.arange(ring.shape[0]) * step, x0:x1]


def _yuv_columns_numpy(turned, y, cb, cr, c420, step, x0, x1, ry, rb, rr):
    rows = np.arange(ry.shape[0]) * step
    cols = np.arange(x0, x1, 1 if turned else 2)
    ry[:] = y[rows, x0:x1]
    for c, ring in ((cb, rb), (cr, rr)):
        ring[:] = _chroma_numpy(c, rows, cols, c420, turned)


def _scatter_numpy(ring, e, x, i, p, out):
    out[i, :, p] = ring[e, :, x]


def _scatter_mean_numpy(ring, e, x, i, p, out):
    out[i, :, p] = _mean(out[i, :, p], ring[e, :, x])


def _fill_empty_numpy(plane, lost, vertical, value):
    for i in np.flatnonzero(lost.any(axis=1)):
        at = lost[i] if vertical else lost[i][:, None]
        np.copyto(plane[i], value, where=at & (plane[i] == 0))
