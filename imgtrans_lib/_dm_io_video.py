"""drawManeuver の動画 I/O (IOVideoMixin)

含むもの:
- _resolve_out_color_meta / _input_matrix : 出力に付ける色のタグと、素材の YUV が従う係数
- _build_ffmpeg_cmd : 出力形式毎の ffmpeg コマンド生成 (H.265/ProRes/HDR/SDR)
- _build_ffmpeg_cmd_legacy : 同、legacy_color = True のとき用 (色を直す前のコマンド)
- _open_video_sink  : ffmpeg/PyAV シンクをオープン
- _write_video_frame: シンクへ 1 フレームを書き込み (RGB/YUV, HDR/SDR 自動切替)
- _close_video_sink : シンクをクローズ
- yuv420_to_rgb     : YUV420 planar → RGB 静的変換ヘルパ
"""
import re
import sys
import subprocess
import cv2
import numpy as np

from ._color import MATRICES
from ._hw_encode import to_hw_h265, to_hw_prores
from ._utils import append_to_logfile


class IOVideoMixin:
    def _resolve_out_color_meta(self):
        """出力の (color_primaries, color_trc, colorspace) を決定する。
        force_hdr_mode 指定があればそれに従い、None の場合は入力に追従する。
        入力が bt709 (SDR 10bit 含む) の場合は bt709 のまま維持し、
        HDR (PQ/HLG) として誤タグ付けしない。
        transfer 不明の 10bit 入力は、係数が bt709 なら SDR (以前の版が書いた SDR ProRes は
        係数のタグしか持たない)、それ以外は従来通り PQ とみなす。"""
        if self.force_hdr_mode == "hlg":
            return "bt2020", "arib-std-b67", "bt2020nc"
        if self.force_hdr_mode == "pq":
            return "bt2020", "smpte2084", "bt2020nc"
        in_trc = getattr(self, "input_transfer", None)
        if in_trc in (None, "unknown") and self.input_colorspace == "bt709" and not self.legacy_color:
            in_trc = "bt709"
        if in_trc == "arib-std-b67":
            return "bt2020", "arib-std-b67", "bt2020nc"
        if in_trc == "bt709":
            # SDR (8bit / 10bit bt709) → bt709 を維持
            return "bt709", "bt709", "bt709"
        return "bt2020", "smpte2084", "bt2020nc"

    def _input_matrix(self):
        """素材の YUV が従う係数の名前 (_color.MATRICES のキー)。

        タグが無いときは、10bit なら出力のタグと同じ決め方 (bt709 でなければ BT.2020)、
        8bit なら再生ソフトと同じ決め方 (HD 以上は BT.709、SD は BT.601) で補う。"""
        if self.input_colorspace in MATRICES:
            return self.input_colorspace
        if self.is_morethan_8bit:
            return "bt709" if self.input_transfer == "bt709" else "bt2020nc"
        return "bt709" if max(self.width, self.height) >= 1280 else "smpte170m"

    def _build_ffmpeg_cmd(self, out_path: str, width: int, height: int, fps: float, out_type: int, use_yuv_native=None):
        """
        出力タイプに応じて ffmpeg の Popen コマンド配列を作る。
        use_yuv_native: stdin へ YUV のまま流すときの pix_fmt ("yuv422p10le" / "yuv444p10le")。
                        None / False なら rgb48le を流す。

        流す画素の色と、ファイルに書く色の両方を必ず明示する。ffmpeg は指定が無いと
        素材に関係なく BT.601 の係数で変換し、色がずれる。係数かレンジが違うときだけ
        scale で変換し、同じなら値に手を加えない。
        """
        if self.legacy_color or out_type == self.OUT_H264:
            return self._build_ffmpeg_cmd_legacy(out_path, width, height, fps, out_type, bool(use_yuv_native))
        if out_type not in self._ENCODERS:
            raise ValueError(f"Unsupported out_type: {out_type}")
        enc = self._ENCODERS[out_type]
        to_sdr = out_type in (self.OUT_H265_SDR, self.OUT_PRORES_422_SDR)
        pri, trc, mat = ("bt709",) * 3 if to_sdr else self._resolve_out_color_meta()

        def tags(matrix, color_range):
            return ["-color_primaries", pri, "-color_trc", trc,
                    "-colorspace", matrix, "-color_range", color_range]

        if use_yuv_native:
            pix_fmt = use_yuv_native
            src, src_range = self._input_matrix(), ("pc" if self.input_color_range == "pc" else "tv")
            if not to_sdr and src in ("bt709", "bt2020nc"):
                mat = src       # 値はそのまま書くので、係数のタグは素材に合わせる
            in_tags = tags(src, src_range)
            convert = [] if (src, src_range) == (mat, "tv") else [
                "-vf", f"scale=in_color_matrix={MATRICES[src][3]}:in_range={src_range}"
                       f":out_color_matrix={MATRICES[mat][3]}:out_range=tv"]
        else:
            pix_fmt = "rgb48le"
            in_tags = ["-color_primaries", pri, "-color_trc", trc]
            convert = ["-vf", f"scale=out_color_matrix={MATRICES[mat][3]}:out_range=tv"]

        codec = ["-c:v", enc["codec"], "-pix_fmt", enc["pix_fmt"]]
        if "profile" in enc:
            codec += ["-profile:v", enc["profile"]]
        if out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444):
            codec += ["-vendor", "apl0"]
        if "tagv" in enc:
            codec += ["-tag:v", enc["tagv"]]
        if enc["codec"] == "libx265":
            params = enc["x265_params"]
            if trc == "arib-std-b67":
                params = "hdr-opt=1:repeat-headers=1:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc"
            elif trc == "bt709":
                params = "repeat-headers=1:hdr-opt=0:colorprim=bt709:transfer=bt709:colormatrix=bt709"
            codec += ["-x265-params", re.sub(r"colormatrix=\w+", f"colormatrix={mat}", params)]

        cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", pix_fmt,
               "-s:v", f"{width}x{height}", "-r", str(fps), *in_tags, "-i", "-",
               *convert, *codec, *tags(mat, "tv"), out_path]
        return cmd

    def _build_ffmpeg_cmd_legacy(self, out_path: str, width: int, height: int, fps: float, out_type: int, use_yuv_native: bool = False):
        """
        _build_ffmpeg_cmd の、色を直す前の版 (legacy_color = True のとき)。
        use_yuv_native=True の場合、入力は yuv422p10le (planar) を stdin で流す。
        それ以外は rgb48le の RAW を stdin で流し込む前提。
        """
        cmd = ["ffmpeg", "-y"]

        if out_type == self.OUT_H264:
            enc = self._ENCODERS[self.OUT_H264]
            cmd += [
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",            # stdinは8bit
                "-s:v", f"{width}x{height}",
                "-r", str(fps),
                "-i", "-",                      # stdin
                "-c:v", enc["codec"],
                "-preset", enc.get("preset", "fast"),
                "-crf", enc.get("crf", "23"),
                "-pix_fmt", enc["pix_fmt"],     # 出力はyuv420p
                "-tag:v", enc.get("tagv", "avc1"),
                out_path
            ]

        elif out_type == self.OUT_H265:
            enc = self._ENCODERS[self.OUT_H265]

            # 出力色メタデータ（SDR bt709 入力は bt709 のまま維持）
            out_pri, out_trc, out_mat = self._resolve_out_color_meta()

            cmd += [
                "-f", "rawvideo",
                "-pix_fmt", "rgb48le",          # stdinは16bit
                "-color_primaries", out_pri,     # 入力RGBの色域を明示
                "-color_trc", out_trc,           # 入力RGBのトランスファーを明示
                "-colorspace", out_mat,          # 入力RGBの変換マトリクスを明示
                "-s:v", f"{width}x{height}",
                "-r", str(fps),
                "-i", "-",                      # stdin← ここまでが「入力側」の設定
                "-c:v", enc["codec"],
                "-pix_fmt", enc["pix_fmt"],  # 出力はyuv420p10le#← ここからが「出力側」の設定
                "-tag:v", enc["tagv"],
            ]

            # === トランスファー別の x265 パラメータ ===
            if out_trc == "arib-std-b67":
                cmd += [
                    "-x265-params",
                    (
                        "hdr-opt=1:repeat-headers=1:"
                        "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc"
                    ),
                ]
            elif out_trc == "smpte2084":
                cmd += [
                    "-x265-params",
                    enc["x265_params"]  # 既存のPQ用パラメータをそのまま利用
                ]
            else:
                # SDR bt709 (10bit のまま、HDRメタデータなし)
                cmd += [
                    "-x265-params",
                    "repeat-headers=1:hdr-opt=0:colorprim=bt709:transfer=bt709:colormatrix=bt709",
                ]

            cmd.append(out_path)

        elif out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444):
            enc = self._ENCODERS[out_type]

            # 出力色メタデータ（SDR bt709 入力は bt709 のまま維持）
            out_pri, trc, out_mat = self._resolve_out_color_meta()

            # prores_ks は -color_primaries/-color_trc を colr atom に書かない。
            # まず一時ファイルにエンコード → remux で colr を後付けする。
            self._prores_colr = {
                "primaries": out_pri,
                "trc": trc,
                "space": out_mat,
                "range": "tv",
            }
            if use_yuv_native:
                # YUV-native: RGB→YUV変換なし、色バイアスゼロ
                cmd += [
                    "-f", "rawvideo",
                    "-pix_fmt", "yuv422p10le",       # YUVプレーンを直接入力
                    "-s:v", f"{width}x{height}",
                    "-r", str(fps),
                    "-color_primaries", out_pri,
                    "-color_trc", trc,
                    "-colorspace", out_mat,
                    "-color_range", "tv",
                    "-i", "-",
                    "-c:v", enc["codec"],
                    "-pix_fmt", enc["pix_fmt"],
                    "-profile:v", enc["profile"],
                    "-vendor", "apl0",
                    "-color_primaries", out_pri,
                    "-color_trc", trc,
                    "-colorspace", out_mat,
                    "-color_range", "tv",
                    out_path,
                ]
            else:
                cmd += [
                    "-f", "rawvideo",
                    "-pix_fmt", "rgb48le",
                    "-color_primaries", out_pri,     # 入力RGBの色域を明示
                    "-color_trc", trc,               # 入力RGBのトランスファーを明示
                    "-colorspace", out_mat,          # 入力RGBの変換マトリクスを明示
                    "-s:v", f"{width}x{height}",
                    "-r", str(fps),
                    "-i", "-",
                    "-c:v", enc["codec"],
                    "-pix_fmt", enc["pix_fmt"],
                    "-profile:v", enc["profile"],
                    "-vendor", "apl0",
                    "-color_primaries", out_pri,     # 出力メタデータ
                    "-color_trc", trc,               # 出力メタデータ
                    "-colorspace", out_mat,
                    "-color_range", "tv",
                    out_path,
                ]

        elif out_type == self.OUT_H265_SDR:
            cmd += [
                "-f", "rawvideo",
                "-pix_fmt", "rgb48le",       # stdinは16bit
                "-s:v", f"{width}x{height}",
                "-r", str(fps),
                "-i", "-",                   # stdin
                "-c:v", "libx265",
                "-pix_fmt", "yuv422p10le",   # SDR10bitを維持
                "-tag:v", "hvc1",
                "-x265-params", "repeat-headers=1:hdr-opt=0:colorprim=bt709:transfer=bt709:colormatrix=bt709",
                out_path
            ]

        elif out_type == self.OUT_PRORES_422_SDR:
            cmd += [
                "-f", "rawvideo",
                "-pix_fmt", "rgb48le",       # stdinは16bit
                "-s:v", f"{width}x{height}",
                "-r", str(fps),
                "-i", "-",                   # stdin
                "-c:v", "prores_ks",
                "-pix_fmt", "yuv422p10le",
                "-profile:v", "3",           # HQ
                "-color_primaries", "bt709",
                "-colorspace", "bt709",
                "-color_trc", "bt709",
                out_path
            ]
        elif out_type == self.OUT_H265_HW:
            # === H.265 VideoToolbox ハードウェアエンコード (HDR10 10bit) ===
            enc = self._ENCODERS[self.OUT_H265_HW]
            cmd += [
                "-f", "rawvideo",
                "-pix_fmt", "rgb48le",          # stdinは16bit
                "-s:v", f"{width}x{height}",
                "-r", str(fps),
                "-i", "-",                      # stdin
                "-c:v", enc["codec"],            # hevc_videotoolbox
                "-pix_fmt", enc["pix_fmt"],      # p010le (10bit)
                "-profile:v", enc["profile"],    # main10
                "-tag:v", enc["tagv"],           # hvc1
            ]

            # 出力色メタデータ（SDR bt709 入力は bt709 のまま維持）
            out_pri, out_trc, out_mat = self._resolve_out_color_meta()
            cmd += [
                "-color_primaries", out_pri,
                "-colorspace", out_mat,
                "-color_trc", out_trc,
            ]

            cmd += [out_path]

        else:
            raise ValueError(f"Unsupported out_type: {out_type}")

        return cmd
    
    def _open_video_sink(self, out_path: str, width: int, height: int, fps: float, out_type: int, use_yuv_native=None):
        print(sys._getframe().f_code.co_name)
        """
        書き出し先を用意。use_yuv_native は _build_ffmpeg_cmd と同じ (YUV のまま流すときの pix_fmt)。
        - HDR系(OUT_H265/PRORES系) or 入力が >8bit → ffmpeg stdin
        - それ以外（SDR 8bit H.264 等）→ OpenCV VideoWriter
        戻り値: ("ffmpeg", Popen) or ("cv2", cv2.VideoWriter)
        """
        #将来的には、ここにH264も加えてFFmpegに統一したい
        if out_type in (self.OUT_H265, self.OUT_PRORES_422, self.OUT_PRORES_4444, self.OUT_H265_SDR, self.OUT_PRORES_422_SDR, self.OUT_H265_HW):
            print(f"FFmpeg Out (yuv_native={use_yuv_native})")
            # FFmpeg パイプ
            cmd = self._build_ffmpeg_cmd(out_path, width, height, fps, out_type, use_yuv_native=use_yuv_native)
            if self.hw_prores:
                cmd = to_hw_prores(cmd, width, height)
            if self.hw_h265:
                cmd = to_hw_h265(cmd, width, height, self.hw_h265_quality, self.legacy_color)
            print("FFmpeg CMD:", " ".join(cmd))
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self._last_out_path = out_path   # colr remux 用に保存
            return "ffmpeg", proc
        else:
            # OpenCV VideoWriter（SDR 8bit）または、１０ビットだとしてもH264アウトの場合は、OpenCVで処理する
            print("OpenCV Out")
            if out_type == self.OUT_H264:
                fourcc = cv2.VideoWriter_fourcc(*"avc1")  # H.264
                ext_ok = out_path.lower().endswith(".mp4")
                if not ext_ok:
                    out_path += ".mp4"
            else:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(out_path, fourcc, fps, (int(width), int(height)), True)
            return "cv2", vw
        
    def _write_video_frame(self, sink_kind: str, sink_obj, frame, out_type: int,
                       xy_trans_out: bool=False, rotate_direction: bool=False,
                       use_yuv_native: bool=False):
        """
        1フレーム書き込み。
        - sink_kind == 'ffmpeg': RGB16 (uint16) またはYUV planes を stdin に流す
        - sink_kind == 'cv2'   : そのまま cv2.VideoWriter.write
        use_yuv_native=True の場合、frame は (Y, Cb, Cr) の tuple。
        """

        # === YUV-native パス ===
        if use_yuv_native and sink_kind == "ffmpeg":
            y, cb, cr = frame
            if xy_trans_out:
                if rotate_direction:
                    y  = y.transpose(1, 0)[:, ::-1]
                    cb = cb.transpose(1, 0)[:, ::-1]
                    cr = cr.transpose(1, 0)[:, ::-1]
                else:
                    y  = y.transpose(1, 0)[::-1]
                    cb = cb.transpose(1, 0)[::-1]
                    cr = cr.transpose(1, 0)[::-1]
            # planar: Y全画素 → Cb → Cr (4:2:2 なら Cb / Cr は半幅)
            for plane in (y, cb, cr):
                sink_obj.stdin.write(np.ascontiguousarray(plane, dtype=np.uint16))
            return

        # === 回転・XY変換（RGBパス）===
        if xy_trans_out:
            if rotate_direction:
                frame = frame.transpose(1,0,2)[:, ::-1]
            else:
                frame = frame.transpose(1,0,2)[::-1]

        if sink_kind == "ffmpeg":
            if out_type == self.OUT_H264 :
                # --- H.264 (8bit SDR) ---
                rgb8 = frame.astype(np.uint8)
                sink_obj.stdin.write(rgb8.tobytes())
            else:
                # --- H.265 / ProRes (HDR, 16bit) ---
                if not self.is_morethan_8bit:
                    # print("SDR (8bit) の保存")
                    # SDR (8bit) を16bitに引き上げ
                    rgb8 = frame[..., ::-1].astype(np.uint8)  # BGR→RGB OpenCvで処理していたため
                    # rgb16 = (rgb8.astype(np.uint16) * 257)
                    # rgb_lin = rgb16.astype(np.float32) / 65535.0
                    # # === OETF: 出力モード選択 ===
                    # rgb_out = self.pq_oetf(rgb_lin)
                    # # === 16bit整数に戻す ===
                    # rgb16 = np.clip(rgb_out * 65535.0, 0, 65535).astype(np.uint16)
                    sink_obj.stdin.write(rgb8.tobytes())
                else:
                    if self.force_hdr_mode != None : #入力のフォーマットから動画フォーマットを変更する場合。
                        # print("HDR入力 (HLG or PQ)")
                        # HDR入力 (HLG or PQ)
                       
                        if self.input_transfer == "arib-std-b67" and self.force_hdr_mode == "pq": # HLG入力 PQ out
                            # === EOTF: HLGならリニア化 ===
                            rgb = frame.astype(np.float32) / 65535.0
                            rgb_lin = self.hlg_eotf(rgb)
                            # === OETF: 出力モード選択 ===
                            rgb_out = self.pq_oetf(rgb_lin)
                            # === 16bit整数に戻す ===
                            rgb16 = np.clip(rgb_out * 65535.0, 0, 65535).astype(np.uint16)
                        elif self.input_transfer == "smpte2084" and self.force_hdr_mode == "hlg" :   # PQ入力 HLG out
                            rgb = frame.astype(np.float32) / 65535.0
                            rgb_lin = self.pq_eotf(rgb)   
                            rgb_out = self.hlg_oetf(rgb_lin)
                            # === 16bit整数に戻す ===
                            rgb16 = np.clip(rgb_out * 65535.0, 0, 65535).astype(np.uint16)
                        else: 
                            # print(" PyAV rgb48le → そのまま1")
                            rgb16 = frame.astype(np.uint16)
                        
                    else :
                        #sony A7s などの１０ビットはもともとリニアフォーマット
                        # PyAV rgb48le → そのまま
                        # print(" PyAV rgb48le → そのまま2")
                        rgb16 = frame.astype(np.uint16)
                    # print("ffmpeg CMD:", " ".join(cmd))
                    # print("frame dtype:", frame.dtype, "shape:", frame.shape)
                    sink_obj.stdin.write(rgb16.tobytes())
        else:
            # cv2.VideoWriter は BGR を期待 → パイプライン内部の RGB から変換
            sink_obj.write(cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_RGB2BGR))

    # def _write_video_frame(
    # self,
    # sink_kind: str,
    # sink_obj,
    # frame,
    # out_type: int,
    # xy_trans_out: bool = False,
    # rotate_direction: bool = False
    # ):
    #     # print(sys._getframe().f_code.co_name)
    #     """
    #     1フレーム書き込み。
    #     - sink_kind == 'ffmpeg' のとき: RGB16 (uint16) を stdin に流す
    #     - sink_kind == 'cv2' のとき: そのまま cv2.VideoWriter.write
    #     """

    #     if xy_trans_out:
    #         if rotate_direction:
    #             frame = frame.transpose(1, 0, 2)[:, ::-1]
    #         else:
    #             frame = frame.transpose(1, 0, 2)[::-1]

    #     if sink_kind == "ffmpeg":
    #         if out_type == self.OUT_H264:
    #             # H.264 は 8bit 前提
    #             rgb8 = frame.astype(np.uint8)  # すでにRGBなので変換不要
    #             sink_obj.stdin.write(rgb8.tobytes())
    #         else:
    #             # H.265 / ProRes は 16bit 前提
    #             if not self.is_morethan_8bit:
    #                 # 入力が8bitなら16bitに引き上げ
    #                 rgb8 = frame[..., ::-1].astype(np.uint8)
    #                 rgb16 = (rgb8.astype(np.uint16) * 257)  # 0–255 → 0–65535
    #             else:
    #                 rgb16 = frame.astype(np.uint16)
    #             # print("before:", self.input_transfer, 
    #             #     "min:", frame.min(), "max:", frame.max(), 
    #             #     "mean:", frame.mean(axis=(0,1)))
    #             # print("after:", self.input_transfer, 
    #             #     "min:", rgb16.min(), "max:", rgb16.max(), 
    #             #     "mean:", rgb16.mean(axis=(0,1)))
    #             sink_obj.stdin.write(rgb16.tobytes())
    #     else:
    #         sink_obj.write(frame)


    def _close_video_sink(self, sink_kind: str, sink_obj):
        print(sys._getframe().f_code.co_name)
        """ シンクのクローズ """
        if sink_kind == "ffmpeg":
            try:
                if sink_obj.stdin:
                    sink_obj.stdin.flush()
                    sink_obj.stdin.close()
            except Exception as e:
                print(f"⚠️ Failed to close FFmpeg stdin: {e}")
            finally:
                try:
                    code = sink_obj.wait()
                    if code == 0:
                        print("✅ FFmpeg process finished.")
                    else:
                        msg = f"⚠️ ffmpeg がエラーで終わりました (終了コード {code})。書き出した動画は途中で切れている可能性があります。"
                        print(msg)
                        append_to_logfile(msg)
                except Exception as e:
                    print(f"⚠️ FFmpeg wait() failed: {e}")

            # ProRes colr atom 後付け remux
            # 注: _build_ffmpeg_cmd で入力側・出力側の両方に
            # -color_primaries / -color_trc / -colorspace を直接指定済みのため
            # remux は不要。スキップする。
            if getattr(self, "_prores_colr", None):
                print("ℹ️ colr atom はエンコード時に直接付与済み（remuxスキップ）")
                self._prores_colr = None
        else:
            sink_obj.release()

    # added 20251001
    def yuv420_to_rgb(yuv_planes, width, height):
        Y, U, V = yuv_planes

        # 10bit → float 正規化 (0..1)
        Y = Y.astype(np.float32) / 1023.0
        U = U.astype(np.float32) / 1023.0
        V = V.astype(np.float32) / 1023.0

        # U, V をYのサイズに拡大（最近傍 or バイリニア）
        U_up = cv2.resize(U, (width, height), interpolation=cv2.INTER_LINEAR)
        V_up = cv2.resize(V, (width, height), interpolation=cv2.INTER_LINEAR)

        # オフセット補正（YUV→YCbCr）
        U_up = U_up - 0.5
        V_up = V_up - 0.5

        # === Rec.2020 (non-constant luminance) の変換行列 ===
        # R = Y + 1.4746 * Cr
        # G = Y - 0.1645 * Cb - 0.5714 * Cr
        # B = Y + 1.8814 * Cb

        R = Y + 1.4746 * V_up
        G = Y - 0.1645 * U_up - 0.5714 * V_up
        B = Y + 1.8814 * U_up

        # クリップして16bitに戻す
        rgb = np.stack([R, G, B], axis=-1)
        rgb = np.clip(rgb, 0.0, 1.0)
        rgb16 = (rgb * 65535).astype(np.uint16)

        return rgb16
        
    # added 20250921
