"""drawManeuver のフレーム処理 (FrameProcMixin)

含むもの:
- print_progress     : 進捗表示 (時間 / メモリ / フレーム)
- _open_pyav         : PyAV で動画を開く (復号は全コアを使う)
- _yuv_native_format  : YUV のまま通すか、RGB を経由するかの判定
- _yuv_buffers / _buffer_bytes_per_pixel : 出力バッファと、その大きさ
- _slit_writer / _still_rgb : バッファへの書き写しと、静止画への取り出し
- _process_frame*    : 1 フレームをスリットスキャンして images[] に書き込み
                       (new_transprocess / videos_transprocess は _slit_writer を使う)
- _build_frame_map   : maneuver 配列から {frame: (出力枚の配列, 出力位置の配列)} を構築
- _iterate_frames    : 入力動画/シーケンスをフレーム単位で取り出すジェネレータ
- _determine_output_path / _should_render_now / _should_open_sink
- _render_images_to_sink / _render_images_to_sink_yuv : セパレート毎の書き出し
"""
import sys
import gc
from functools import partial

import av
import cv2
import numpy as np

from ._color import yuv10_to_rgb16
from ._slit_writer import SlitWriter
from ._utils import frame_to_ndarray
from ._jit_kernels import (
    _HAS_NUMBA,
    _process_frame_vertical_jit,
    _process_frame_horizontal_jit,
)


class FrameProcMixin:
    @staticmethod
    def _open_pyav(path):
        """動画を開いて (container, stream) を返す。

        PyAV の既定はスライス単位の並列だけで、HEVC などではほぼ 1 コアでしか復号しない。
        AUTO にするとコマ単位でも並列になる (4K HEVC 4:2:2 で 24 → 110 fps)。結果は同じ。"""
        container = av.open(str(path))
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        return container, stream

    def _is_plain_prores(self, out_type):
        """色を直す前から YUV のまま通していた組み合わせか (ProRes、回転なし、素材 1 本)"""
        return (out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444)
                and self.input_rotation == 0
                and len(self.depth_to_sel_recfps) == 0 and len(self.another_videos) == 0)

    def _yuv_native_format(self, out_type, keeps_tmp=False, xy_trans_out=False):
        """RGB に変換せず YUV のまま通せるときの、出力バッファの形式 (pix_fmt)。通せなければ None

        YUV のままなら変換の係数を取り違えることがなく、全画面の変換が要らないぶん速い。
        keeps_tmp: 途中経過を tmp/*.npy に残す書き出しか (rendered_npys_to_mov で読める RGB にする)"""
        same_transfer = self.force_hdr_mode is None or (
            self.input_transfer == {"pq": "smpte2084", "hlg": "arib-std-b67"}.get(self.force_hdr_mode))
        if not self.is_morethan_8bit or not same_transfer:
            return None
        plain_prores = self._is_plain_prores(out_type)
        if self.legacy_color:
            return "yuv422p10le" if plain_prores else None
        prores = out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444)
        if self._input_is_rgb() or not prores and (
                keeps_tmp or self.input_pix_fmt not in ("yuv420p10le", "yuv422p10le")):
            return None
        # 静止画など、RGB 経由のときにスリットごとの色差が残っていたものは、4:4:4 にして残す
        if out_type == self.OUT_STILL or xy_trans_out or (
                out_type == self.OUT_PRORES_4444 and not plain_prores):
            return "yuv444p10le"
        return "yuv422p10le"

    def _input_is_rgb(self):
        return (self.input_pix_fmt or "").startswith(("gbr", "rgb", "bgr"))

    def _rgb_matrix(self):
        """RGB へ変換するときの係数の名前。None なら swscale の既定 (BT.601、色を直す前と同じ)"""
        return None if self.legacy_color else self._input_matrix()

    def _buffer_bytes_per_pixel(self, yuv_format):
        """出力バッファの 1 画素あたりのバイト数 (分割数の見積もり用)"""
        if yuv_format == "yuv422p10le":
            return 4    # 16bit の Y と、幅が半分の Cb / Cr
        return 6 if self.is_morethan_8bit else 3

    @staticmethod
    def _yuv_buffers(frames, height, width, yuv_format):
        """YUV のまま通すときの出力バッファ (Y, Cb, Cr)"""
        chroma_width = width if yuv_format == "yuv444p10le" else (width + 1) // 2
        return tuple(np.zeros((frames, height, w), dtype=np.uint16)
                     for w in (width, chroma_width, chroma_width))

    def _slit_writer(self, frame_map, wr_arrays, images, yuv, out_type, slit_step, gap=0):
        """読み込みループ用の SlitWriter。yuv が None なら images (RGB) へ書く"""
        return SlitWriter(frame_map, wr_arrays, self.scan_direction, rgb=images, yuv=yuv,
                          slit_step=slit_step, gap=gap, rotation=self._active_rotation,
                          mean_chroma=not self._is_plain_prores(out_type))

    def _still_rgb(self, images, yuv, i):
        """出来上がった i 枚目を、静止画として保存する RGB で返す"""
        if yuv is None:
            return images[i]
        return yuv10_to_rgb16(*(plane[i] for plane in yuv), self._input_matrix(),
                              full_range=self.input_color_range == "pc")

    def print_progress(self,
                    current: int,
                    total: int,
                    color_code: str = "31",
                    suffix: str = "",
                    newline: bool = False):
        """
        進捗バーを表示する（常に1本のみ）
        current   : 現在の進行数
        total     : 全体数
        color_code: ANSIカラーコード (31=赤, 32=緑, 33=黄など)
        suffix    : バーの後に表示する文字列（fps, ms/slit など）
        """
        current = int(current)
        total   = max(1, int(total))  # ゼロ割り防止

        filled = int(current * self.progressbarsize / total)
        empty  = self.progressbarsize - filled
        bar = '■' * filled + '.' * empty
        percent = current / total * 100

        # print(f"\r\033[K[\033[{color_code}m{bar}\033[39m] {percent:.0f}% {suffix}", end="")
        if newline:
            end_char = "\n"
        else:
            end_char = ""

        sys.stdout.write(
            f"\r\033[K[\033[{color_code}m{bar}\033[39m] {percent:.0f}% {suffix}{end_char}"
        )
        sys.stdout.flush()

    #added 20250921
    # def _process_frame(
    #     self, img, frame_index, wr_arrays, images, seq_read_s,
    #     minz, maxz, totalnum, totalslits,
    #     stime, memory_report=False, memory_stats=None,
    #     progress_interval=100
    #     ):
    #     """
    #     1フレーム処理（スキャン＋進捗表示＋メモリ監視）
    #     """
    #     last_size = 0
    #     slitscounter = 0
    #     for i, wr in enumerate(wr_arrays, start=seq_read_s):
    #         indices = np.where(wr[:, 1] == frame_index)[0]
    #         if indices.size == 0:
    #             continue
    #         if self.scan_direction % 2 == 0:  # 横スキャン
    #             for p in indices:
    #                 images[i - seq_read_s, p, :] = img[wr[p, 0], :]
    #         else:  # 縦スキャン
    #             for p in indices:
    #                 images[i - seq_read_s, :, p] = img[:, wr[p, 0]]
    #         slitscounter += indices.size
    #         last_size = indices.size

    #     # --- 時間計測 ---
    #     etime = time.time()
    #     interval = ((etime - stime) / (last_size or 1)) * 1000

    #     # --- 進捗表示（間引き可能） ---
    #     if frame_index % progress_interval == 0:
    #         suffix = (
    #             f"frame{(frame_index - minz)/totalnum*100:.02f}% "
    #             f"({minz}>{frame_index}>{maxz}) "
    #             f"Slits{slitscounter/totalslits*100:.03f}% "
    #             f"({slitscounter}/{int(totalslits)}) : {round(interval,2)}ms/slit"
    #         )
    #         self.print_progress(
    #             current=frame_index - minz,
    #             total=totalnum,
    #             color_code="33",
    #             suffix=suffix
    #         )

    #     # --- メモリ使用状況を記録 ---
    #     if memory_report and memory_stats is not None:
    #         vmem = psutil.virtual_memory()
    #         memory_stats.append([
    #             interval, images.nbytes, vmem.total, vmem.available,
    #             vmem.used, vmem.percent, vmem.active, vmem.inactive,
    #             vmem.wired, vmem.free
    #         ])

    #2025-1004書き換え　np.where 全廃止 → 代わりに frame_to_indices を使う
    #2026-0320 Numba JIT 高速化
    def _process_frame(
        self, img, frame_index, frame_to_indices, wr_arrays, images,gap=0,slit_step=1):
        slits = frame_to_indices.get(frame_index, [])
        if not slits:
            print("処理するスリットなし",frame_index)
            return 0

        # 配列化
        i_arr = np.array([i for i, _ in slits], dtype=np.int32)
        p_arr = np.array([p for _, p in slits], dtype=np.int32)

        if _HAS_NUMBA:
            # --- Numba JIT 高速パス ---
            src_coords = wr_arrays[i_arr, p_arr, 0].astype(np.int32)
            if self.scan_direction % 2 == 0:
                img_h = img[:, ::slit_step] if slit_step != 1 else img
                _process_frame_horizontal_jit(img_h, i_arr, p_arr, src_coords, images, gap)
            else:
                img_v = img[::slit_step] if slit_step != 1 else img
                _process_frame_vertical_jit(img_v, i_arr, p_arr, src_coords, images, gap)
        else:
            # --- Numba未対応時: 従来のNumPyパス ---
            if self.scan_direction % 2 == 0:
                src_y = wr_arrays[i_arr, p_arr, 0]
                images[i_arr + gap, p_arr, :] = img[src_y, ::slit_step]
            else:
                for i_val, p_val in zip(i_arr, p_arr):
                    src_x = wr_arrays[i_val, p_val, 0]
                    images[i_val + gap, :, p_val] = img[::slit_step, src_x]

        return len(slits)   # ← このフレームで処理したスリット数を返す

    @staticmethod
    def _yuv10_cols_to_rgb48(y, cb, cr):
        """10bit limited-range YUV → 16bit RGB 変換 (抽出済みの列/行のみ)。legacy_color 用。
        係数は swscale の既定 (BT.601)。出力側の ffmpeg も BT.601 で戻す H.265
        (out_type 2 / 5) なら打ち消し合うが、ProRes と out_type 7 では色がずれる。"""
        yf  = (y.astype(np.float32)  -  64.0) * (65535.0 / 876.0)
        cbf = (cb.astype(np.float32) - 512.0) * (65535.0 / 896.0)
        crf = (cr.astype(np.float32) - 512.0) * (65535.0 / 896.0)
        r = yf + 1.402 * crf
        g = yf - 0.344136 * cbf - 0.714136 * crf
        b = yf + 1.772 * cbf
        rgb = np.stack((r, g, b), axis=-1)
        return np.clip(rgb, 0, 65535).astype(np.uint16)

    def _process_frame_col_rgb(
        self, frame, frame_index, frame_map, wr_arrays, images, gap=0, slit_step=1):
        """_process_frame の列先抽出版 (PyAV RGB経由パス用)。
        フレーム全面を rgb48le 変換せず、このフレームが参照される
        列(縦スキャン)/行(横スキャン)だけを YUV プレーンから抜き出して
        RGB 変換する。addSlicePlane(full_range=True) のように
        1ソースフレームあたりの参照スリット数が少ない場合、
        全画面 RGB 変換 (フレームあたり数十ms) をほぼゼロにできる。
        images への書き込み配置は _process_frame と同一。"""
        slits = frame_map.get(frame_index)
        if slits is None:
            print("処理するスリットなし", frame_index)
            return 0
        # 420系10bit は chroma 高さが半分なので 422 に揃える (yuv-native と同じ)
        if frame.format.name != "yuv422p10le":
            frame = frame.reformat(format="yuv422p10le")
        w = frame.width
        y_img  = np.frombuffer(frame.planes[0], dtype=np.uint16).reshape(
            frame.planes[0].height, frame.planes[0].line_size // 2)[:, :w]
        cb_img = np.frombuffer(frame.planes[1], dtype=np.uint16).reshape(
            frame.planes[1].height, frame.planes[1].line_size // 2)[:, :w // 2]
        cr_img = np.frombuffer(frame.planes[2], dtype=np.uint16).reshape(
            frame.planes[2].height, frame.planes[2].line_size // 2)[:, :w // 2]

        i_arr, p_arr = slits
        src_coords = wr_arrays[i_arr, p_arr, 0].astype(np.int32)
        to_rgb = self._yuv10_cols_to_rgb48 if self.legacy_color else partial(
            yuv10_to_rgb16, matrix=self._input_matrix(), full_range=self.input_color_range == "pc")

        if self.scan_direction % 2 == 1:
            # 縦スキャン: 列抽出 (422 の chroma は水平半幅 → x//2)
            y_c  = y_img[::slit_step, src_coords]        # (H_eff, n)
            cb_c = cb_img[::slit_step, src_coords // 2]
            cr_c = cr_img[::slit_step, src_coords // 2]
            rgb = to_rgb(y_c, cb_c, cr_c)  # (H_eff, n, 3)
            for k in range(len(i_arr)):
                images[i_arr[k] + gap, :, p_arr[k]] = rgb[:, k]
        else:
            # 横スキャン: 行抽出 (chroma は水平半幅 → repeat で全幅化)
            y_r  = y_img[src_coords, ::slit_step]        # (n, W_eff)
            cb_r = np.repeat(cb_img[src_coords], 2, axis=1)[:, :w][:, ::slit_step]
            cr_r = np.repeat(cr_img[src_coords], 2, axis=1)[:, :w][:, ::slit_step]
            rgb = to_rgb(y_r, cb_r, cr_r)  # (n, W_eff, 3)
            images[i_arr + gap, p_arr, :] = rgb

        return len(i_arr)

    # ====================================================================
    # transprocess 用ヘルパー群 (2026-03 追加)
    # ====================================================================

    def _build_frame_map(self, wr_arrays, fps_scale=1):
        """
        frame_to_indices を NumPy でベクトル化構築する。
        旧: Python 二重ループ O(N*M) → 新: NumPy O(N*M) だがC層で実行

        戻り値: dict[int, (np.ndarray, np.ndarray)]
            key   = frame_index (z値)
            value = (i_arr, p_arr) — 共にint32の1D配列
        """
        # wr_arrays shape: (n_frames, n_slits, >=2)  列1がz値
        z_all = wr_arrays[:, :, 1]  # shape (F, S)
        if fps_scale != 1:
            z_keys = (z_all * fps_scale).astype(np.int32)
        else:
            z_keys = z_all.astype(np.int32)

        # フラットにして (i, p) のインデックスを作る
        n_frames, n_slits = z_keys.shape
        i_idx, p_idx = np.mgrid[0:n_frames, 0:n_slits]
        z_flat = z_keys.ravel()
        i_flat = i_idx.ravel().astype(np.int32)
        p_flat = p_idx.ravel().astype(np.int32)

        # ソートしてグルーピング
        order = np.argsort(z_flat, kind='mergesort')
        z_sorted = z_flat[order]
        i_sorted = i_flat[order]
        p_sorted = p_flat[order]

        # 境界を見つける
        breaks = np.where(np.diff(z_sorted) != 0)[0] + 1
        z_groups = np.split(z_sorted, breaks)
        i_groups = np.split(i_sorted, breaks)
        p_groups = np.split(p_sorted, breaks)

        frame_map = {}
        for zg, ig, pg in zip(z_groups, i_groups, p_groups):
            frame_map[int(zg[0])] = (ig, pg)

        return frame_map

    def _process_frame_v2(self, img, frame_index, frame_map, wr_arrays,
                          images, gap=0, slit_step=1):
        """
        _process_frame のベクトル化版。
        縦スキャンも完全ベクトル化（ループ廃止）。
        """
        entry = frame_map.get(frame_index)
        if entry is None:
            return 0

        i_arr, p_arr = entry
        src_coords = wr_arrays[i_arr, p_arr, 0]  # 参照座標

        if self.scan_direction % 2 == 0:
            # 横スキャン: images[i, p, :] = img[src_y, ::step]
            images[i_arr + gap, p_arr, :] = img[src_coords, ::slit_step]
        else:
            # 縦スキャン: images[i, :, p] = img[::step, src_x]
            # 完全ベクトル化: src列を一括gather → transpose代入
            cols = img[::slit_step, src_coords]  # shape (H_eff, N)
            # cols[:, k] → images[i_arr[k]+gap, :, p_arr[k]]
            # advanced indexing で一括代入
            dest_i = i_arr + gap
            # images の shape: (F, H_eff, S, 3) ではなく (F, H_eff, S) (3ch は最終軸)
            # 実際 images shape = (F, H, S, 3)... いや (F, H, S) は scan_direction=1 のとき
            # images[dest_i, :, p_arr] に cols.T の各行を入れたい
            # images[dest_i[k], :, p_arr[k]] = cols[:, k]
            # → numpy advanced indexing: 軸0,2 を指定、軸1 は全スライス
            for k in range(len(i_arr)):
                images[dest_i[k], :, p_arr[k]] = cols[:, k]

        return len(i_arr)

    def _iterate_frames(self, minz, maxz, needed_frames, fps_for_pyav=None):
        """
        ソースフレームを順番に yield する統一ジェネレータ。
        OpenCV / PyAV の分岐を呼び出し側から隠蔽する。

        yields: (frame_index: int, frame_data: np.ndarray)
        """
        if self.container is not None:
            # === PyAV ===
            pyav_fmt = "rgb48le" if self.is_morethan_8bit else "rgb24"
            read_fps = fps_for_pyav if fps_for_pyav else self.inputmovfps
            start_sec = minz / read_fps
            start_pts = int(start_sec / self.stream.time_base)
            self.container.seek(start_pts, stream=self.stream,
                                any_frame=False, backward=True)
            for frame in self.container.decode(self.stream):
                idx = int(round(frame.pts * self.stream.time_base * read_fps))
                if idx < minz:
                    continue
                if idx > maxz:
                    break
                if idx not in needed_frames:
                    continue
                yield idx, frame_to_ndarray(frame, pyav_fmt, rotation=self._active_rotation,
                                            matrix=self._rgb_matrix())
                needed_frames.discard(idx)
                if not needed_frames:
                    break
        else:
            # === OpenCV ===
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(minz))
            num = int(minz)
            while num <= int(maxz):
                ret, frame = self.cap.read()
                if not ret:
                    break
                if num in needed_frames:
                    # OpenCV は BGR で返すが、パイプライン全体は RGB 統一
                    yield num, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    needed_frames.discard(num)
                    if not needed_frames:
                        break
                num += 1

    def _determine_output_path(self, videostr, out_type, s, sep_start_num, sepVideoOut):
        """出力ファイルパスを決定する"""
        ext = '.mov' if out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444,
                                      self.OUT_PRORES_422_SDR) else '.mp4'
        if sepVideoOut <= 0:
            return videostr + ext
        elif sepVideoOut == 1:
            return f"{videostr}_sep{s}" + ext
        else:
            block_start = s - ((s - sep_start_num) % sepVideoOut)
            block_end = block_start + sepVideoOut - 1
            return f"{videostr}_sep{block_start}-{block_end}" + ext

    def _should_render_now(self, s, sep_start_num, sep_end_num, sepVideoOut, separate_num):
        """このセグメント s の後にレンダリングすべきか判定"""
        if sepVideoOut == 1 or separate_num == 1:
            return True
        if sepVideoOut > 1:
            at_block_end = (s - sep_start_num) % sepVideoOut == sepVideoOut - 1
            at_last = s == sep_end_num - 1
            return at_block_end or at_last
        return False

    def _should_open_sink(self, s, sep_start_num, sepVideoOut, separate_num):
        """このセグメント s の前にsinkを開くべきか判定"""
        if sepVideoOut <= 1 or separate_num == 1:
            return True
        return (s - sep_start_num) % sepVideoOut == 0

    def _render_images_to_sink(self, images, sink_kind, sink_obj, out_type,
                               xy_trans_out, rotate_direction):
        """images配列をビデオsinkに書き出す"""
        for i in range(images.shape[0]):
            if out_type == 0:
                img_name = f"img/{self.ORG_NAME}_{i}p{self.imgtype}"
                self._save_image_with_profile(img_name, images[i])
            else:
                self._write_video_frame(sink_kind, sink_obj, images[i], out_type,
                                        xy_trans_out=xy_trans_out,
                                        rotate_direction=rotate_direction)
            if i % 50 == 0:  # gc.collectの頻度を大幅削減（毎フレーム→50フレーム毎）
                gc.collect()
            self.print_progress(current=i, total=images.shape[0],
                                color_code="31", suffix=f"rendering {i}/{images.shape[0]}")
        print()

    def _render_images_to_sink_yuv(self, img_y, img_cb, img_cr, sink_kind, sink_obj, out_type,
                                    xy_trans_out, rotate_direction):
        """YUV-native: Y/Cb/Crプレーンをビデオsinkに書き出す"""
        n_frames = img_y.shape[0]
        for i in range(n_frames):
            frame_tuple = (img_y[i], img_cb[i], img_cr[i])
            self._write_video_frame(sink_kind, sink_obj, frame_tuple, out_type,
                                    xy_trans_out=xy_trans_out,
                                    rotate_direction=rotate_direction,
                                    use_yuv_native=True)
            if i % 50 == 0:
                gc.collect()
            self.print_progress(current=i, total=n_frames,
                                color_code="31", suffix=f"rendering(YUV) {i}/{n_frames}")
        print()

       #added 2023 10/6
