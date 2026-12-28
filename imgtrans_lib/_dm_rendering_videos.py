"""drawManeuver の連結ソースレンダリング (VideosRenderingMixin)

複数の連続した映像クリップ (例: 立川→柴崎公園 と 柴崎公園→甲州街道) を
**1 本の映像として** レンダリングするための拡張。

    bm = drawManeuver(paths[0], 1, ...)      # 出力名・HDR判定は先頭クリップから
    bm.set_videos(paths)                     # 連結レイアウトを確定 (self.count = 合計)
    ... 軌道を組む (z は連結全体の通しフレーム番号) ...
    bm.videos_transprocess(...)              # new_transprocess と同じ引数

videos_transprocess は new_transprocess (2026-09-09 時点) の **複製** に、
フレーム読み出しだけ連結対応の差し替えを入れたもの。new_transprocess 本体は
一切変更していない。複製元との差分は gen_videos_mixin.py (scratch) の置換 4 箇所:
  1. 先頭で連結レイアウトを表示し、fps プロキシ / 複数fps を無効化
  2. PyAV デコードループ  → _iter_concat_frames_pyav()
  3. OpenCV 読み込みループ → _iter_concat_frames_cv2()
  4. (3) に伴う num += 1 の削除

set_videos() を呼ばなければ VIDEO_PATH 1 本で動き、new_transprocess と同じ結果になる。

制約:
  - 全クリップの解像度は同じであること (違えば例外)。fps / pix_fmt / transfer は
    違っても動くが警告する (色が変わるので実用上は揃えること)。
  - 低fpsプロキシ (auto_fps_proxy) と another_fps_dir は連結モードでは使わない。
"""
import os
import gc
import csv
import math
import time
import json
import shutil
import subprocess
import inspect
import psutil
import cv2
import numpy as np
import av

from .hdr_io import oetf_from_scene_linear

from ._utils import append_to_logfile, frame_to_ndarray, probe_video_rotation, returnfps


class VideosRenderingMixin:

    # ------------------------------------------------------------------
    # 連結レイアウト
    # ------------------------------------------------------------------
    def set_videos(self, paths):
        """複数クリップを 1 本の映像として扱う。self.count を合計フレーム数にする。

        Args:
            paths: 再生順に並べたファイルパスのリスト。先頭は __init__ に渡したものと
                   同じである必要はないが、出力名/HDR判定は __init__ の映像に従う。
        Returns:
            (offsets, counts): 各クリップの先頭フレーム番号 (連結全体での通し) と長さ
        """
        paths = [str(p) for p in paths]
        if not paths:
            raise ValueError("set_videos: paths が空")
        for p in paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(p)

        counts, fpss, sizes, fmts = [], [], [], []
        for p in paths:
            cap = cv2.VideoCapture(p)
            n = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            f = float(cap.get(cv2.CAP_PROP_FPS))
            cap.release()
            # PyAV 側のフレーム数と突き合わせ (コンテナによっては 0 が返る)
            try:
                c = av.open(p)
                st = c.streams.video[0]
                n_av = int(st.frames or 0)
                c.close()
            except Exception:
                n_av = 0
            if n_av and n_av != n:
                print(f"⚠ set_videos: フレーム数が cv2={n} / PyAV={n_av} で不一致: {os.path.basename(p)} (cv2 を採用)")
            if n <= 0:
                raise RuntimeError(f"set_videos: フレーム数を取得できない: {p}")
            counts.append(n); fpss.append(f); sizes.append((w, h))
            fmts.append(self._probe_fmt(p))

        # 解像度は揃っていないと slit の座標が壊れるので例外
        if len(set(sizes)) != 1:
            raise ValueError(f"set_videos: 解像度が揃っていない: {list(zip(paths, sizes))}")
        if sizes[0] != (int(self.width), int(self.height)):
            raise ValueError(f"set_videos: __init__ の映像 {int(self.width)}x{int(self.height)} と違う解像度: {sizes[0]}")
        # fps / フォーマットは警告のみ
        if len(set(round(x, 3) for x in fpss)) != 1:
            print(f"⚠ set_videos: fps が揃っていない: {fpss} (先頭の inputmovfps={self.inputmovfps} を全クリップに使う)")
        base_fmt = (getattr(self, "input_pix_fmt", None), getattr(self, "input_transfer", None))
        for p, fm in zip(paths, fmts):
            if fm != base_fmt:
                print(f"⚠ set_videos: pix_fmt/transfer が先頭と違う: {os.path.basename(p)} {fm} != {base_fmt}")

        offsets = [0]
        for n in counts[:-1]:
            offsets.append(offsets[-1] + n)
        self.VIDEO_PATHS = paths
        self.video_counts = counts
        self.video_offsets = offsets
        self.count = float(sum(counts))          # __init__ と同じく float
        print(f"🎞 set_videos: {len(paths)} clips → total {int(self.count)} frames "
              f"({self.count / self.recfps:.2f}s @ recfps {self.recfps})")
        for k, (p, o, n) in enumerate(zip(paths, offsets, counts)):
            print(f"    [{k}] z {o:>8d} .. {o + n - 1:>8d}  {os.path.basename(p)}")
        append_to_logfile("set_videos: " + " + ".join(os.path.basename(p) for p in paths)
                          + f" total={int(self.count)}")
        return offsets, counts

    @staticmethod
    def _probe_fmt(path):
        """ffprobe で (pix_fmt, color_transfer) を返す。取れなければ (None, None)。"""
        try:
            out = subprocess.check_output(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=pix_fmt,color_transfer", "-of", "json", path])
            st = (json.loads(out.decode("utf-8", "ignore")).get("streams") or [{}])[0]
            return (st.get("pix_fmt"), st.get("color_transfer"))
        except Exception:
            return (None, None)

    def _concat_layout(self):
        """(paths, offsets, counts)。set_videos 未使用なら VIDEO_PATH 1 本。"""
        paths = getattr(self, "VIDEO_PATHS", None)
        if not paths:
            return [self.VIDEO_PATH], [0], [int(round(self.count))]
        return paths, self.video_offsets, self.video_counts

    def concat_locate(self, z):
        """連結全体のフレーム番号 z → (クリップ番号, クリップ内フレーム番号)。"""
        paths, offs, cnts = self._concat_layout()
        z = int(z)
        for k, (o, n) in enumerate(zip(offs, cnts)):
            if o <= z < o + n:
                return k, z - o
        raise IndexError(f"z={z} は連結範囲 0..{int(self.count) - 1} の外")

    # ------------------------------------------------------------------
    # フレーム読み出し (連結対応)
    # ------------------------------------------------------------------
    def _iter_concat_frames_pyav(self, start, stop, needed_frames):
        """z=start..stop のうち needed_frames にあるフレームを、クリップをまたいで
        z 順に (z, av.VideoFrame) で返す。needed_frames は呼び出し側が消費
        (remove) していくので、空になったら打ち切る。"""
        paths, offs, cnts = self._concat_layout()
        fps = self.inputmovfps
        for k, (path, off, cnt) in enumerate(zip(paths, offs, cnts)):
            g0, g1 = off, off + cnt - 1
            if g1 < start or g0 > stop:
                continue
            if not needed_frames:
                return
            l_start = max(start, g0) - off
            l_stop = min(stop, g1) - off
            if len(paths) > 1:
                print(f"\n  ▶ clip[{k}] {os.path.basename(path)}: local {l_start}..{l_stop} (z {l_start + off}..{l_stop + off})")
            container = av.open(path)
            try:
                stream = container.streams.video[0]
                start_pts = int((l_start / fps) / stream.time_base)
                container.seek(start_pts, stream=stream, any_frame=False, backward=True)
                for frame in container.decode(stream):
                    li = int(round(frame.pts * stream.time_base * fps))
                    if li < l_start:
                        continue
                    if li > l_stop:
                        break
                    gi = li + off
                    if gi not in needed_frames:
                        continue
                    yield gi, frame
                    if not needed_frames:
                        return
            finally:
                container.close()

    def _iter_concat_frames_cv2(self, start, stop):
        """z=start..stop を連結順に (z, RGB ndarray) で返す (8bit / OpenCV 経路)。"""
        paths, offs, cnts = self._concat_layout()
        for k, (path, off, cnt) in enumerate(zip(paths, offs, cnts)):
            g0, g1 = off, off + cnt - 1
            if g1 < start or g0 > stop:
                continue
            l_start = max(start, g0) - off
            l_stop = min(stop, g1) - off
            if len(paths) > 1:
                print(f"\n  ▶ clip[{k}] {os.path.basename(path)}: local {l_start}..{l_stop} (z {l_start + off}..{l_stop + off})")
            cap = cv2.VideoCapture(path)
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, l_start)
                li = l_start
                while li <= l_stop:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    yield li + off, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    li += 1
            finally:
                cap.release()

    # ------------------------------------------------------------------
    # new_transprocess の複製 (連結読み出し版)
    # ------------------------------------------------------------------
    def videos_transprocess(self,separate_num=None,sep_start_num=0,sep_end_num=None,out_type=1,xy_trans_out=False,render_mode=0,title_atr:str=None,title_replace:str=None,tmp_para_images=False,del_data=True,auto_memory_clear=False,memory_report=False,tmp_save = False,render_clip_start=0,render_clip_end=None,tmp_path_base = None,slit_step=1,scan_step=1,use_pyav=False,auto_fps_proxy=True,col_rgb=None):
        # slit_step: スリットレングス縮小 (1=等倍, 2=1/2, 3=1/3, 4=1/4)
        # scan_step: スキャンナムズ間引き (1=等倍, 2=1/2, 3=1/3, 4=1/4) — self.data非破壊
        # col_rgb: 列先抽出RGBパイプライン (None=自動判定, True=強制ON, False=OFF)
        # ---- 連結ソース (videos_transprocess 固有) ----
        # set_videos() 済みなら複数クリップを 1 本の映像として読む。未設定なら
        # VIDEO_PATH 1 本 (= new_transprocess と同じ動き)。
        _paths, _offs, _cnts = self._concat_layout()
        print(f"🎞 videos_transprocess: {len(_paths)} clip(s), total frames={int(self.count)}")
        for _k, (_p, _o, _c) in enumerate(zip(_paths, _offs, _cnts)):
            print(f"    [{_k}] z {_o:>8d} .. {_o + _c - 1:>8d}  ({_c} frames)  {os.path.basename(_p)}")
        if len(_paths) > 1:
            if auto_fps_proxy:
                print("    (連結モードでは低fpsプロキシは使わない: auto_fps_proxy=False)")
                auto_fps_proxy = False
            if len(self.depth_to_sel_recfps) > 0:
                raise RuntimeError("videos_transprocess: 複数fpsソース (another_fps_dir) との併用は未対応")
        if slit_step < 1: slit_step = 1
        if scan_step < 1: scan_step = 1
        eff_height = int(self.height) // slit_step
        eff_width  = int(self.width)  // slit_step
        if slit_step > 1 or scan_step > 1:
            print(f"slit_step={slit_step}, scan_step={scan_step}: output reduced (slit: {int(self.height)}→{eff_height} / {int(self.width)}→{eff_width}, scan_nums: {self.data.shape[1]}→{self.data.shape[1]//scan_step})")
        # yuv420p10le は以前 PyAV の rgb48le 変換バグで色が壊れたため拒否していたが、
        # 現在は frame_to_ndarray() が 422p10le 経由で正しく変換するため許可

        if self.cap is not None and self.cap.get(cv2.CAP_PROP_FRAME_COUNT) < 1 :
            print(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) == 0.0)
            print("capに読み込ませた映像データが外れてる。transprcocessを連続的に実行する場合にcap.releaseされたままの状態になるため、再度読み込ませる必要がある。")
            self.cap = cv2.VideoCapture(self.VIDEO_PATH)

        if np.amin(self.data[:,:,-1])<0:
            print("z<0,error")
            append_to_logfile("z<0,error")
            return
        if np.amax(self.data[:,:,-1])>self.count:
            print("z>video_count,error,data_zmax:",np.amax(self.data[:,:,1])," > count:",self.count)
            append_to_logfile("z>video_count,error,data_zmax:"+str(np.amax(self.data[:,:,1]))+" > count:"+str(self.count))
            # return
        #self.outfpsはグローバルで定義

        if render_clip_end == None : render_clip_end = self.data.shape[0]
        render_range =render_clip_end-render_clip_start
        #HDR対応
        color_depth = 16 if getattr(self, "input_bit_depth", 8) > 8 else 8
        num_channels = 3
        file_size_bytes = (render_range*(self.slit_length//slit_step)*(self.data.shape[1]//scan_step) * color_depth * num_channels) / 8
        # Convert the file size to megabytes (1 MB = 1024 * 1024 bytes)
        file_size_megabytes = file_size_bytes / (1024 * 1024)
        if separate_num == None :
            separate_num = math.ceil(file_size_megabytes /((psutil.virtual_memory().available/(1024)**2)* (self.memory_percent/100)))
        print("separate_num=",separate_num,"active memory=",(psutil.virtual_memory().available/(1024)**2),"mb")
        if sep_end_num == None:sep_end_num = separate_num
        runFirstTime = time.time()
        XY_Name = "Y" if self.scan_direction%2 == 0 else "X"
        videostr = self.ORG_NAME+"_"+self.out_name_attr if render_mode == 0 or render_mode == 2 else self.ORG_NAME+"_"+self.out_name_attr+"("+str(sep_start_num)+"-"+str(sep_end_num)+"sep)"
        if render_mode == 3 and tmp_path_base == None: 
            if title_atr != None : 
                tmp_path_base = self.ORG_NAME+"_"+self.out_name_attr+title_atr
            else:
                tmp_path_base = self.ORG_NAME+"_"+self.out_name_attr 

        if title_replace is not None:
            videostr = title_replace
        else:
            if self.embedHistory_intoName == False :
                videostr = self.ORG_NAME+"_process"+str(self.log)
            if title_atr != None : videostr+=title_atr
        append_to_logfile("transprocess:"+str(separate_num)+"separate")
        append_to_logfile("active memory="+str(psutil.virtual_memory().available/(1024)**2)+"mb")
        append_to_logfile("memory_usage="+str(((file_size_megabytes / separate_num) / (psutil.virtual_memory().available/(1024)**2))*100)+"%")
        append_to_logfile(videostr)
        rotate_direction = False
        print("framecount=",render_range,"(",render_range/self.recfps,"sec)",XY_Name+"(out)=",self.data.shape[1],"refer(in"+XY_Name+"-out"+XY_Name+"-ZP)=",self.data.shape[2])
        _data_slice = self.data[render_clip_start:render_clip_end]
        print("z min-max =",np.amin(_data_slice[:,:,-1]),np.amax(_data_slice[:,:,-1]))
        print("space min-max =",np.amin(_data_slice[:,:,0]),np.amax(_data_slice[:,:,0]))
        append_to_logfile("outfps="+str(self.outfps))
        append_to_logfile("framecount="+str(render_range))
        append_to_logfile("z min-max ="+str(np.amin(_data_slice[:,:,-1]))+"-"+str(np.amax(_data_slice[:,:,-1])))
        append_to_logfile("space min-max ="+str(np.amin(_data_slice[:,:,0]))+"-"+str(np.amax(_data_slice[:,:,0])))
       
        #audioようにfloatで計算していたのをintへ戻す。この方法だと小数点以下は切り捨て
        # scan_step: axis=1を間引き（self.data非破壊）
        wr_array = self.data[render_clip_start:render_clip_end, ::scan_step, :].astype(np.int32)

        # 分割の切れ目の数値を格納する配列を初期化
        cut_points = []
        if render_clip_start != 0 :cut_points.append(render_clip_start)
        # 切れ目を計算して配列に追加
        for i in range(1,separate_num):
            cut = wr_array.shape[0] * i // separate_num  # 整数の除算を使用して切れ目を計算
            cut_points.append(cut+render_clip_start)
        if render_clip_end != self.data.shape[0] : cut_points.append(render_clip_end)
        self.maneuver_2dplot(x_positions=cut_points,s_frame=render_clip_start,e_frame=render_clip_end)

        if del_data :
            #メモリの最適化のため
            del self.data

        if out_type == 0:
            if os.path.isdir("img")==False:
                os.makedirs("img")
        if self.sepVideoOut != 1:  #sepVideoOut　はglobal関数。セパレートしない場合、rawでnpアレイファイルをテンポファイルとしてハードディスクに貯めておき、全てのアレイが準備できてからレンダリングする。そのためHD容量を100GBとか普通に食う。
            if os.path.isdir("tmp")==False:
                os.makedirs("tmp")
        
        # === 低fpsプロキシ自動生成 ===
        # 読み込みフレーム数が多い場合、低fps版を作ってから読んだ方が速ければ
        # 自動でプロキシを生成し複数fpsレンダリングに切り替える
        if auto_fps_proxy:
            self._prepare_fps_proxies(render_clip_start, render_clip_end)

        # HDR 対応 / PyAV選択
        # is_morethan_8bit または use_pyav=True のとき PyAV を使う
        if self.is_morethan_8bit or use_pyav:
            if out_type == 1 and self.is_morethan_8bit:
                out_type = 2
            self.container = av.open(self.VIDEO_PATH)
            self.stream = self.container.streams.video[0]
            self.cap = None
        else:
            self.cap = cv2.VideoCapture(self.VIDEO_PATH)
            self.container = None
        self._active_rotation = getattr(self, "input_rotation", 0)
        # HDR 対応 / PyAV選択ここまで

        # === YUV-native パイプライン判定 ===
        # HDR 10bit + ProRes + 同一トランスファー → RGB変換を回避し色精度を維持
        _hdr_mode_matches = (
            self.force_hdr_mode is None
            or (self.force_hdr_mode == "pq" and getattr(self, "input_transfer", "") == "smpte2084")
            or (self.force_hdr_mode == "hlg" and getattr(self, "input_transfer", "") == "arib-std-b67")
        )
        use_yuv_native = (
            self.is_morethan_8bit
            and out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444)
            and _hdr_mode_matches
            and out_type != 0
            and self.container is not None  # PyAVが必要
            # 回転メタデータ付き入力は RGB 経由で回転を適用する必要がある
            and getattr(self, "input_rotation", 0) == 0
            # 複数fpsレンダリング時は RGB 経由のソース切替パスを使う
            and len(self.depth_to_sel_recfps) == 0
        )
        if use_yuv_native:
            print("🎨 YUV-native pipeline: ON (RGB変換スキップ、色精度最大)")
        else:
            print("🎨 YUV-native pipeline: OFF (RGB経由)")

        # === 列先抽出RGBパイプライン判定 (col_rgb) ===
        # RGB経由の PyAV パスで、1ソースフレームから参照されるスリット数が
        # 少ない場合 (addSlicePlane full_range 等)、フレーム全面の rgb48le
        # 変換をやめ、必要な列/行だけ YUV プレーンから抜き出して RGB 変換する。
        # 巨大な長尺ソースでは全画面 RGB 変換がデコードと同等以上のコストの
        # ため、これを省くとほぼデコード速度の下限までレンダリングが速くなる。
        # YUV-native が ON のときは不要 (そちらが優先)。
        use_col_rgb = False
        if (col_rgb is not False
                and not use_yuv_native
                and self.is_morethan_8bit
                and self.container is not None       # PyAVが必要
                and getattr(self, "input_rotation", 0) == 0  # 回転はRGB経由で適用
                and len(self.depth_to_sel_recfps) == 0):     # 複数fpsパスは対象外
            z_all = wr_array[:, :, 1].ravel()
            avg_refs = z_all.size / max(np.unique(z_all).size, 1)
            # 自動判定: 平均参照スリット数が少ないときだけ有効
            # (多い場合は swscale の全画面一括変換の方が速い)
            use_col_rgb = True if col_rgb else avg_refs <= 64
        if use_col_rgb:
            print("🎯 col-extract RGB pipeline: ON (参照列のみYUV→RGB変換)")

        # === 単一シンクへのストリーミング判定 ===
        # sepVideoOut==0 (既定) で複数セグメントの場合、従来は生データ全量を
        # tmp/*.npy に退避してから結合していた (ディスクを数十〜百GB消費し、
        # 空き容量が足りないと np.save が失速/失敗して止まる)。
        # tmp を残す必要がない通常レンダリングでは、最初のセグメントでシンクを
        # 開き、各セグメントを計算後すぐ書き込む (ディスク消費 = 最終動画のみ)。
        stream_single = (
            self.sepVideoOut == 0 and out_type != 0
            and not tmp_save and not tmp_para_images
            and render_mode in (0, 1)
        )
        if stream_single and separate_num > 1:
            print(f"📼 streaming single-sink: ON "
                  f"(tmp退避なしで {separate_num} セグメントを逐次書き込み)")
        try:
            _free_gb = shutil.disk_usage(".").free / 1e9
            print(f"disk free: {_free_gb:.1f} GB")
        except Exception:
            pass

        if render_mode < 3 : #3の場合は、tmpの書き出しのみを行う。
            for s in range(sep_start_num,sep_end_num):
                # メモリ統計を格納するためのリスト
                if memory_report : memory_stats = []
                if self.scan_direction % 2 == 1:
                    img_shape = (eff_height, int(wr_array.shape[1]), 3)
                else:
                    img_shape = (int(wr_array.shape[1]), eff_width, 3)
                base_images_frame_num = wr_array.shape[0]//separate_num
                images_frame_num = base_images_frame_num
                if s == separate_num-1:  # 端数は全体の最終セグメントのみ（sep_end_num だと部分レンダリングで次区間と重複）
                    images_frame_num +=  wr_array.shape[0] % separate_num
                
                print("img-declare",int(s*wr_array.shape[0]/separate_num),"->",int((s+1)*wr_array.shape[0]/separate_num))
                # HDR対応
                image_dtype = np.uint16 if self.is_morethan_8bit else np.uint8
                if use_yuv_native:
                    # YUV-native: Y/Cb/Crプレーン別バッファ（RGB変換なし）
                    n_slits = int(wr_array.shape[1])
                    if self.scan_direction % 2 == 1:
                        # vertical scan: (F, H, slits)
                        img_y  = np.zeros((images_frame_num, eff_height, n_slits), dtype=np.uint16)
                        img_cb = np.zeros((images_frame_num, eff_height, (n_slits + 1) // 2), dtype=np.uint16)
                        img_cr = np.zeros((images_frame_num, eff_height, (n_slits + 1) // 2), dtype=np.uint16)
                    else:
                        # horizontal scan: (F, slits, W)
                        img_y  = np.zeros((images_frame_num, n_slits, eff_width), dtype=np.uint16)
                        img_cb = np.zeros((images_frame_num, n_slits, eff_width // 2), dtype=np.uint16)
                        img_cr = np.zeros((images_frame_num, n_slits, eff_width // 2), dtype=np.uint16)
                    images = None  # RGBバッファは使わない
                    print(f"YUV buffers: Y={img_y.shape}, Cb={img_cb.shape}, Cr={img_cr.shape}")
                else:
                    images = np.zeros((images_frame_num, *img_shape), dtype=image_dtype)
                    img_y = img_cb = img_cr = None
                print("images.dtype =", image_dtype, img_shape if not use_yuv_native else "YUV-native")

                seq_read_s=int(s*base_images_frame_num)
                seq_read_e=int(seq_read_s+images_frame_num)#分割できなかった余剰フレームは最後の演算の時に加える

                #ビデオの設定
                interval_first = None
                minz = np.amin(wr_array[seq_read_s:seq_read_e,:,1])
                maxz = np.amax(wr_array[seq_read_s:seq_read_e,:,1])
                print("minz",minz)
                print("maxz",maxz)
                #depthが低いー高い
                # print("depth=", self.depth_to_sel_recfps[seq_read_s:seq_read_e])
                # 配列内の全ての値が同一かどうかをチェック
                if len(self.depth_to_sel_recfps[render_clip_start+seq_read_s:render_clip_start+seq_read_e]) > 0 :
                    fps_conversion = True
                else : fps_conversion = False
                print("fps_conversion=",fps_conversion)
                totalnum=maxz-minz
                totalslits=wr_array.shape[0]/separate_num*wr_array.shape[1]
                slitscounter=0
                next_update = totalslits // 100  # 1%ごと
                if totalnum == 0 : totalnum=1
                progresscale=self.progressbarsize/totalnum
                # progressAllScale=self.progressbarsize/(round(self.count))
                writingTotalNum=int(wr_array.shape[0]/separate_num)
                writingScale = self.progressbarsize/writingTotalNum
                if minz < 0 :
                    print("z<0,error")
                    return
                num = minz
                print("count",self.count)
                print("processing-Frames",writingTotalNum)
                # print("num=",num)
                if self.cap == None and self.container == None : # 画像ファイルのリストを取得、動画ではなくシーケンスの連番を、ソースとして使う
                    sstime = time.time()
                    image_files = [f for f in os.listdir(self.ORG_PATH +"/"+ self.ORG_NAME) if f.endswith(('.png', '.jpg', '.tif' ,'.jpeg', '.bmp','.npy'))]
                    image_files.sort()  # ソートして順番を保証
                    # S区間の配列をソートし、重複を省略した一時配列を作成
                    sorted_unique_array = np.sort(np.unique(wr_array[int(s*wr_array.shape[0]/separate_num):int((s+1)*wr_array.shape[0]/separate_num),:,1]))
                    for num in sorted_unique_array : 
                        stime = time.time()
                        image_path = os.path.join(self.ORG_PATH +"/"+ self.ORG_NAME, image_files[num])
                        frame = np.load(image_path) if image_path.endswith('.npy') else cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
                        if self.scan_direction%2 == 0 :
                            for i in range(int(s*wr_array.shape[0]/separate_num),int((s+1)*wr_array.shape[0]/separate_num)):
                                wr =np.array(wr_array[i])
                                indices = np.where(wr[:, 1] == num)
                                for p in indices[0]:
                                    images[i,p,:]= frame[wr[p,0],::slit_step]
                                slitscounter += len(indices[0])
                        else :
                            for i in range(int(s*wr_array.shape[0]/separate_num),int((s+1)*wr_array.shape[0]/separate_num)):
                                wr =np.array(wr_array[i])
                                indices = np.where(wr[:, 1] == num)
                                for p in indices[0]:
                                    images[i,:,p]=frame[::slit_step,wr[p,0]]
                                slitscounter += len(indices[0])
                        etime = time.time()
                        Interval = etime - stime
                        if interval_first == None :
                            interval_first = Interval
                        elif Interval < interval_first :
                            interval_first=Interval
                        #progressbar
                        bar= '■'*int((num-minz)*progresscale) + "."*int((totalnum-(num-minz))*progresscale)
                        print(f"\r\033[K[\033[33m{bar}\033[39m] frame{(num-minz)/totalnum*100:.02f}%({minz}>{num}>{maxz}) Slits{slitscounter/totalslits*100:.02f}%({slitscounter}/{int(totalslits)}) : {round(Interval,2)}({round(interval_first,2)})sec/f",end="")
                    print("\r")
                    lbstime = time.time()
                    Interval=lbstime-sstime
                    if out_type > 0 and (self.sepVideoOut == 1 or separate_num == 1) :
                        print("video-preference",round(Interval,2))
                        #HDR分岐対応
                        self.out_videopath = videostr + ('.mov' if out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444, self.OUT_PRORES_422_SDR) else '.mp4')
                        w = int(wr_array.shape[1]) if self.scan_direction % 2 == 1 else eff_width
                        h = eff_height              if self.scan_direction % 2 == 1 else int(wr_array.shape[1])
                        _sink_kind, _sink_obj = self._open_video_sink(self.out_videopath, w, h, self.outfps, out_type, use_yuv_native=use_yuv_native)
                    else : print("file Writing",round(Interval,2))
                    if tmp_para_images :
                        for i in range(int(s*wr_array.shape[0]/separate_num),int((s+1)*wr_array.shape[0]/separate_num)):
                            wstime = time.time()
                            if out_type == 0:
                                img_name="img/"+self.ORG_NAME+"_"+str(i)+"p"+self.imgtype 
                                exec('cv2.imwrite(img_name,img%d)' %(i))
                            elif out_type != 0 :
                                if self.sepVideoOut == 1 or separate_num == 1:
                                    
                                    # HDR分岐
                                    frame_bgr = eval(f"img{i}")

                                    self._write_video_frame(
                                        _sink_kind, _sink_obj,
                                        frame_bgr,
                                        out_type,
                                        xy_trans_out=xy_trans_out,
                                        rotate_direction=rotate_direction
                                    )

                                else :
                                    tmp_name="tmp/"+self.ORG_NAME+"_"+str(i)
                                    exec('np.save(tmp_name,img%d)' %(i))
                            exec("del img%d"%(i))
                            gc.collect()
                            wetime = time.time()
                            knterval = round(wetime-wstime,2)
                            ci=i-int(s*wr_array.shape[0]/separate_num)
                            bar= '■'*int(ci*writingScale)+ "."*int((writingTotalNum-ci)*writingScale)
                            if self.sepVideoOut == 1 or separate_num == 1:
                                print(f"\r\033[K[\033[31m{bar}\033[39m] {ci/writingTotalNum*100:.02f}% ({knterval:.02f})sec/f",end="")
                            else :
                                print(f"\r\033[K[\033[32m{bar}\033[39m] {ci/writingTotalNum*100:.02f}% ({knterval:.02f})sec/f",end="")
                        if self.sepVideoOut == 1  or separate_num == 1 : 
                            self._close_video_sink(_sink_kind, _sink_obj)
                    else : 
                        if out_type > 0 and (self.sepVideoOut != 1 or separate_num != 1):
                            tmp_name="tmp/"+self.ORG_NAME+"_sep-"+str(s)
                            np.save(tmp_name,images)
                            print("npydata_saved")
                        else : 
                            for i in range(int(s*wr_array.shape[0]/separate_num),int((s+1)*wr_array.shape[0]/separate_num)):
                                wstime = time.time()
                                if out_type == 0:
                                    img_name="img/"+self.ORG_NAME+"_"+str(i)+"p"+self.imgtype 
                                    cv2.imwrite(img_name,images[i])
                                if out_type > 0 :
                                    # HDR対応
                                    self._write_video_frame(_sink_kind, _sink_obj, images[i], out_type, xy_trans_out=xy_trans_out, rotate_direction=rotate_direction)
                                gc.collect()
                                wetime = time.time()
                                knterval = round(wetime-wstime,2)
                                ci=i-int(s*wr_array.shape[0]/separate_num)
                                bar= '■'*int(ci*writingScale)+ "."*int((writingTotalNum-ci)*writingScale)
                                if self.sepVideoOut == 1 or separate_num == 1:
                                    print(f"\r\033[K[\033[31m{bar}\033[39m] {ci/writingTotalNum*100:.02f}% ({knterval:.02f})sec/f",end="")
                                else :
                                    print(f"\r\033[K[\033[32m{bar}\033[39m] {ci/writingTotalNum*100:.02f}% ({knterval:.02f})sec/f",end="")
                            if self.sepVideoOut == 1  or separate_num == 1 : self._close_video_sink(_sink_kind, _sink_obj)
                
                    print("done:",s+1,"/",separate_num)
                    append_to_logfile("done:"+str(s+1)+"/"+str(separate_num)+" "+str(round(time.time()-sstime,2))+"sec wrote-Slits:"+str(int(totalslits))+"("+str(round(totalslits/(wr_array.shape[0]*wr_array.shape[1])*100,2))+"%) scan-Frames:"+str(minz)+"->"+str(maxz))
                    print("\r")
                    gc.collect()
                else : 
                    # fpsの違う映像ソースの切り替え
                    if fps_conversion:
                        print("複数fpsレンダリング")
                        renderfps_array=np.unique(self.depth_to_sel_recfps[render_clip_start+seq_read_s:render_clip_start+seq_read_e])
                        print(renderfps_array)
                        # 指定された値
                        for fps in renderfps_array:
                            # 配列内でvが続いているインデックスを見つける
                            print("sel fps=",fps)
                            # HDR 対応 / PyAV選択
                            # ソース毎に回転メタデータが異なる (プロキシは物理回転済み=0) ため更新
                            self._active_rotation = probe_video_rotation(
                                self.another_videos[self.some_recfps_array.index(fps)])
                            if (self.is_morethan_8bit and out_type > 1) or use_pyav:
                                self.container = av.open(self.another_videos[self.some_recfps_array.index(fps)])
                                self.stream = self.container.streams.video[0]
                            else:
                                self.cap=cv2.VideoCapture(self.another_videos[self.some_recfps_array.index(fps)])
                                print("video reload",self.another_videos[self.some_recfps_array.index(fps)])
                                print(self.cap.get(cv2.CAP_PROP_FPS))
                                print(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                            
                            indices_raw = np.where(self.depth_to_sel_recfps[render_clip_start+seq_read_s:render_clip_start+seq_read_e] == fps)[0]
                            diff = np.diff(indices_raw)
                            breaks = np.where(diff > 1)[0] + 1
                            
                            # Splitting the array into subarrays of consecutive numbers
                            some_indices = np.split(indices_raw,breaks)
                            print("some_indices=",len(some_indices))
                            for indices in some_indices :
                                range_start = indices[0]+seq_read_s
                                range_end = indices[-1]+seq_read_s+1
                                print("range_start,range_end=",range_start,range_end)
                                fps_scale=self.renderfps_scales[self.some_recfps_array.index(fps)]
                                print("fps_scale=",fps_scale)
                                #numの切り替え,FPSに応じて、フレーム数を掛け算しないといけない。
                                minz = np.amin(wr_array[range_start:range_end ,:,1])*fps_scale
                                maxz = np.amax(wr_array[range_start:range_end ,:,1])*fps_scale
                                print("minz",minz)
                                print("maxz",maxz)
                                totalnum=maxz-minz
                                totalslits=wr_array.shape[0]/separate_num*wr_array.shape[1]
                                slitscounter=0
                                if totalnum == 0 : totalnum=1
                                progresscale=self.progressbarsize/totalnum
                                writingTotalNum=int(wr_array.shape[0]/separate_num)
                                writingScale = self.progressbarsize/writingTotalNum
                                if minz < 0 :
                                    print("z<0,error")
                                    return
                                num = minz
                                #fpsの異なるソース映像の交換はない,単一の映像データから読み込む場合
                                if (not self.is_morethan_8bit and not use_pyav) or out_type == 1:
                                    print("OpenCv処理",inspect.currentframe().f_lineno)
                                    # === SDR (8bit) → OpenCV ===
                                    self.cap.set(cv2.CAP_PROP_POS_FRAMES,num)
                                    sstime = time.time()
                                    Interval=0
                                    while(self.cap.isOpened()):
                                        ret, frame = self.cap.read()
                                        if ret:
                                            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # BGR→RGB統一
                                        reedfull_bool = num < (maxz+1)
                                        if ret == True and reedfull_bool :
                                            stime = time.time()
                                            if (num > minz or num == minz):
                                                if self.scan_direction%2 == 0 :
                                                    for i in range(range_start,range_end):
                                                        wr =np.array(wr_array[i])
                                                        indices = np.where(np.floor(wr[:, 1]*fps_scale) == np.floor(num))
                                                        for p in indices[0]:
                                                            images[i-seq_read_s,p,:] = frame[wr[p,0],::slit_step]
                                                        slitscounter += len(indices[0])
                                                else :
                                                    for i in range(range_start,range_end):
                                                        wr =np.array(wr_array[i])
                                                        indices = np.where(np.floor(wr[:, 1]*fps_scale) == np.floor(num))
                                                        # print(num,i,len(indices[0]))
                                                        for p in indices[0]:
                                                            # print(num,i,len(indices[0]))
                                                            images[i-seq_read_s,:,p] = frame[::slit_step,wr[p,0]]
                                                        slitscounter += len(indices[0])
                                            num += 1
                                            etime = time.time()
                                            newterval=(etime - stime)/(len(indices[0])+1)*1000
                                            if Interval*3 < newterval and Interval!=0 and auto_memory_clear : 
                                                gc.collect()
                                                print("memoryclear", newterval ,Interval)
                                            Interval = newterval
                                            bar= '■'*int((num-minz)*progresscale) + "."*int((totalnum-(num-minz))*progresscale)
                                            print(f"\r\033[K[\033[33m{bar}\033[39m] frame{(num-minz)/totalnum*100:.02f}%({minz}>{num}>{maxz}) Slits{slitscounter/totalslits*100:.03f}%({slitscounter}/{int(totalslits)}) : {round(Interval,2)}ms/slit",end="")
                                            if memory_report : 
                                                vmem = psutil.virtual_memory()
                                                memory_stats.append([
                                                    Interval,images.nbytes,vmem.total, vmem.available, vmem.used, vmem.percent,
                                                    vmem.active, vmem.inactive, vmem.wired, vmem.free
                                                ])
                                        else: break
                                    print("\r")
                                else : 
                                     # === PyAV読み込み（HDR or use_pyav） ===
                                    pyav_fmt = "rgb24" if (use_pyav and not self.is_morethan_8bit) else "rgb48le"
                                    print(f"PyAV処理 (format={pyav_fmt})")
                                    sstime = time.time()
                                    Interval=0
                                    # wr_arrays = wr_array[seq_read_s:seq_read_e]
                                    wr_arrays = wr_array[range_start:range_end]
                                    # wr_arrays = wr_array[range_start:range_end][indices[0]:indices[-1]]
                                    # # === ここで前処理（1回だけ） ===
                                    frame_to_indices = {} #dictionary型？
                                    for local_i, wr in enumerate(wr_arrays):  # seq_read_s を引いたインデックスで保存
                                        # print("事前にindiciesを作成中：",local_i)
                                        for p, z in enumerate(wr[:, 1]):
                                            frame_to_indices.setdefault(int(z*fps_scale), []).append((local_i, p))
                                    # needed_frames = set(wr_arrays[:, :, 1]*fps_scale.astype(int).ravel())
                                    needed_frames = set((wr_arrays[:, :, 1] * fps_scale).astype(int).ravel())
                                    print(images.shape,len(needed_frames))
                                    
                                    start_time_sec = minz / fps #秒数単位に戻す
                                    start_pts = int(start_time_sec / self.stream.time_base)
                                    self.container.seek(start_pts, stream=self.stream, any_frame=False, backward=True)
                                    for frame in self.container.decode(self.stream):
                                        frame_index = int(round(frame.pts * self.stream.time_base * fps))
                                        # print(frame_index)

                                        if frame_index < minz:
                                            print("ffmpeg continue-1",frame_index)
                                            continue
                                        if frame_index > maxz:
                                            print("ffmpeg break",frame_index)
                                            break
                                        if frame_index not in needed_frames:
                                            print("ffmpeg continue-2",frame_index,fps)                                            
                                            continue
                                        # print("ffmpeg streamline")

                                        img = frame_to_ndarray(frame, pyav_fmt,
                                                               rotation=getattr(self, "_active_rotation",
                                                                                getattr(self, "input_rotation", 0)))

                                        processed = self._process_frame(
                                            img,
                                            frame_index,
                                            frame_to_indices,
                                            wr_arrays,
                                            images,
                                            gap=indices[0],
                                            slit_step=slit_step,
                                        )
                                        # print(processed)
                                        slitscounter += processed

                                        # --- 進捗表示 ---
                                        if slitscounter >= next_update:
                                            self.print_progress(
                                                current=slitscounter,
                                                total=totalslits,
                                                color_code="33",
                                                suffix=f"frame={frame_index} slits={slitscounter}/{totalslits}"
                                            )
                                            next_update += totalslits // 100

                                        # --- 早期終了 ---
                                        needed_frames.remove(frame_index)
                                        if not needed_frames:
                                            break
                                    lbstime = time.time()
                                    Interval=lbstime-sstime

                            print(np.where(renderfps_array == fps)[0][0]+1,"/",len(renderfps_array),"(",fps,"fps)"," done in sep",s+1,"/",separate_num)
                        # print("\r")
                        # lbstime = time.time()
                        # Interval=lbstime-sstime
                        # if self.sepVideoOut == 1 or separate_num == 1:
                        #     print("video-preference",round(Interval,2))
                        #     #HDR分岐
                        #     self.out_videopath = videostr + ('.mov' if out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444, self.OUT_PRORES_422_SDR) else '.mp4')
                        #     w = int(wr_array.shape[1]) if self.scan_direction % 2 == 1 else int(self.width)
                        #     h = int(self.height)        if self.scan_direction % 2 == 1 else int(wr_array.shape[1])

                        #     _sink_kind, _sink_obj = self._open_video_sink(self.out_videopath, w, h, self.outfps, out_type)
                        # else : print("file Writing",round(Interval,2))
                        # if tmp_para_images :
                        #     for i in range(seq_read_s,seq_read_e):
                        #         wstime = time.time()
                        #         if out_type != 1:
                        #             img_name="img/"+self.ORG_NAME+"_"+str(i)+"p"+self.imgtype 
                        #             cv2.imwrite(img_name,images[i-seq_read_s])
                        #         elif out_type != 0 :
                        #             if self.sepVideoOut == 1 or separate_num == 1:
                                        
                        #                 # HDR対応
                        #                 # 1) 区間内のローカルインデックスに正規化
                        #                 li = i - seq_read_s
                        #                 if li < 0 or li >= images.shape[0]:
                        #                     continue  # 念のためガード

                        #                 # 2) フレーム取得
                        #                 frame_bgr = images[li]

                        #                 # 3) 出力（SDRでもHDRでも同じ呼び出しに）
                        #                 self._write_video_frame(
                        #                     _sink_kind, _sink_obj,
                        #                     frame_bgr,
                        #                     out_type,
                        #                     xy_trans_out=xy_trans_out,
                        #                     rotate_direction=rotate_direction
                        #                 )

                        #             else :
                        #                 tmp_name="tmp/"+videostr+"_"+str(i)
                        #                 np.save(tmp_name,images[i-seq_read_s])
                        #         gc.collect()
                        #         wetime = time.time()
                        #         knterval = round(wetime-wstime,2)
                        #         ci=i-int(s*wr_array.shape[0]/separate_num)
                        #         bar= '■'*int(ci*writingScale)+ "."*int((writingTotalNum-ci)*writingScale)
                        #         if self.sepVideoOut == 1 or separate_num == 1:
                        #             print(f"\r\033[K[\033[31m{bar}\033[39m] {ci/writingTotalNum*100:.02f}% ({knterval:.02f})sec/f",end="")
                        #         else :
                        #             print(f"\r\033[K[\033[32m{bar}\033[39m] {ci/writingTotalNum*100:.02f}% ({knterval:.02f})sec/f",end="")
                        #     if self.sepVideoOut == 1  or separate_num == 1 : self._close_video_sink(_sink_kind, _sink_obj)
                        # else:
                        #     if out_type != 0 and self.sepVideoOut != 1 and separate_num != 1:
                        #         wstime = time.time()
                        #         tmp_name="tmp/"+videostr+"_sep-"+str(s)
                        #         np.save(tmp_name,images)
                        #         knterval = round(time.time()-wstime,2)
                        #         print("tmp-npydata_saved",images.shape,knterval,"sec")
                        #     else : 
                        #         print("direct render")
                        #         for i in range(images.shape[0]):
                        #             wstime = time.time()
                        #             if out_type != 1:
                        #                 img_name="img/"+self.ORG_NAME+"_"+str(i)+"p"+self.imgtype 
                        #                 cv2.imwrite(img_name,images[i])
                        #             if out_type != 0 :
                        #                 #HDR対応
                        #                 self._write_video_frame(_sink_kind, _sink_obj, images[i], out_type, xy_trans_out=xy_trans_out, rotate_direction=rotate_direction)
                        #             gc.collect()
                        #             wetime = time.time()
                        #             knterval = round(wetime-wstime,2)
                        #             ci=i
                        #             bar= '■'*int(ci*writingScale)+ "."*int((images.shape[0]-ci)*writingScale)
                        #             if self.sepVideoOut == 1 or separate_num == 1:
                        #                 print(f"\r\033[K[\033[31m{bar}\033[39m] {ci/images.shape[0]*100:.02f}% ({knterval:.02f})sec/f",end="")
                        #             else :
                        #                 print(f"\r\033[K[\033[32m{bar}\033[39m] {ci/images.shape[0]*100:.02f}% ({knterval:.02f})sec/f",end="")
                        #         if self.sepVideoOut == 1  or separate_num == 1 : self._close_video_sink(_sink_kind, _sink_obj)
                        # del images
                        # print("done:",s+1,"/",separate_num)
                        # render_rate = round((time.time()-sstime)/ ((wr_array.shape[0]/separate_num) / 30),2)
                        # # 配列の要素を文字列に変換し、カンマで結合して1つの文字列にする
                        # renderfps_string = ', '.join(renderfps_array.astype(str))
                        # append_to_logfile("done:"+str(s+1)+"/"+str(separate_num)+"("+str(seq_read_s+render_clip_start)+"-"+str(seq_read_e+render_clip_start)+")"+" "+str(round(time.time()-sstime,2))+"sec wrote-Slits:"+str(int(totalslits))+"("+str(round(totalslits/(wr_array.shape[0]*wr_array.shape[1])*100,2))+"%) scan-Frames:"+str(minz)+"->"+str(maxz)+" render_rate="+str(render_rate)+" memory="+str(psutil.virtual_memory().percent)+"%"+" fps=[" + renderfps_string + "]")
                        # print(psutil.virtual_memory())
                        # print("\r")
                        # if memory_report :
                        #     with open('memory_stats'+self.ORG_NAME+'-'+str(s+1)+'-'+str(separate_num)+'.csv', 'w', newline='') as file:
                        #         writer = csv.writer(file)
                        #         # CSV ヘッダー
                        #         writer.writerow([
                        #             'render_time','images_size','total', 'available', 'used', 'percent', 
                        #             'active', 'inactive', 'wired', 'free'
                        #         ])
                        #         # データの書き込み
                        #         writer.writerows(memory_stats)
                        # gc.collect()
                    else :
                        #fpsの異なるソース映像の交換はない,単一の映像データから読み込む場合
                        if (not self.is_morethan_8bit and not use_pyav) or out_type == 1:
                            print("psの異なるソース映像の交換はない,単一の映像データから読み込む場合->OpenCv処理",inspect.currentframe().f_lineno)
                            # === SDR (8bit) → OpenCV ===
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, num)
                            print(self.cap,num,self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, num)
                            sstime = time.time()
                            Interval = 0
                            wr_arrays = wr_array[seq_read_s:seq_read_e]

                            # --- 事前マップ作成 ---
                            frame_to_indices = {}
                            for local_i, wr in enumerate(wr_arrays):
                                for p, z in enumerate(wr[:, 1]):
                                    frame_to_indices.setdefault(int(z), []).append((local_i, p))
                            needed_frames = set(frame_to_indices.keys())
                            # 連結ソース: クリップをまたいで z 順に読む (RGB で返る)
                            for num, frame in self._iter_concat_frames_cv2(int(minz), int(maxz)):
                                if num in needed_frames:
                                    processed = self._process_frame(
                                        frame,
                                        num,
                                        frame_to_indices,
                                        wr_arrays,
                                        images,
                                        slit_step=slit_step,
                                    )
                                    slitscounter += processed
                                    needed_frames.discard(num)
                                    # --- 進捗表示 ---
                                    if slitscounter >= next_update:
                                        self.print_progress(
                                            current=slitscounter,
                                            total=totalslits,
                                            color_code="33",
                                            suffix=f"frame={num} slits={slitscounter}/{totalslits}"
                                        )
                                        next_update += totalslits // 100
                                    if not needed_frames:
                                        break
                            #         lbstime = time.time()
                            #         Interval=lbstime-sstime
                            #         if out_type != 0 and self.sepVideoOut != 1 and separate_num == 1:
                            #             print("video-preference",round(Interval,2))
                            #             #HDR分岐
                            #             self.out_videopath = videostr + ('.mov' if out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444, self.OUT_PRORES_422_SDR) else '.mp4')
                            #             w = int(wr_array.shape[1]) if self.scan_direction % 2 == 1 else int(self.width)
                            #             h = int(self.height)        if self.scan_direction % 2 == 1 else int(wr_array.shape[1])
                            #             _sink_kind, _sink_obj = self._open_video_sink(self.out_videopath, w, h, self.outfps, out_type)
                            #         else : print("file Writing",round(Interval,2))
                            #         if tmp_para_images :
                            #             for i in range(seq_read_s,seq_read_e):
                            #                 wstime = time.time()
                            #                 if out_type != 1:
                            #                     img_name="img/"+self.ORG_NAME+"_"+str(i)+"p"+self.imgtype 
                            #                     cv2.imwrite(img_name,images[i-seq_read_s])
                            #                 elif out_type != 0 :
                            #                     if self.sepVideoOut == 1 or separate_num == 1:
                            #                         if xy_trans_out :
                            #                             if rotate_direction: video.write(images[i].transpose(1,0,2)[:,::-1])
                            #                             else : video.write(images[i].transpose(1,0,2)[::-1])
                            #                         else: video.write(images[i-seq_read_s])
                            #                     else :
                            #                         tmp_name="tmp/"+videostr+"_"+str(i)
                            #                         np.save(tmp_name,images[i-seq_read_s])
                            #                 wetime = time.time()
                            #                 knterval = round(wetime - wstime, 2)
                            #                 ci = i - int(s * wr_array.shape[0] / separate_num)
                            #                 color = "31" if (self.sepVideoOut == 1 or separate_num == 1) else "32"
                            #                 self.print_progress(
                            #                     current = ci,
                            #                     total   = writingTotalNum,
                            #                     color_code = color,
                            #                     suffix = f"({knterval:.02f})sec/f"
                            #                 )
                            #             if self.sepVideoOut == 1  or separate_num == 1 : self._close_video_sink(_sink_kind, _sink_obj)
                            #         else:
                            #             if out_type != 0 and self.sepVideoOut != 1 and separate_num != 1:
                            #                 wstime = time.time()
                            #                 tmp_name="tmp/"+videostr+"_sep-"+str(s)
                            #                 np.save(tmp_name,images)
                            #                 knterval = round(time.time()-wstime,2)
                            #                 print("tmp-npydata_saved",images.shape,knterval,"sec")
                            #             else : 
                            #                 print("direct render")
                            #                 for i in range(int(s*wr_array.shape[0]/separate_num),int((s+1)*wr_array.shape[0]/separate_num)):
                            #                     wstime = time.time()
                            #                     if out_type == 0 :
                            #                         img_name="img/"+self.ORG_NAME+"_"+str(i)+"p"+self.imgtype 
                            #                         cv2.imwrite(img_name,images[i])
                            #                     else :
                            #                         #HDR対応
                            #                         self._write_video_frame(_sink_kind, _sink_obj, images[i], out_type, xy_trans_out=xy_trans_out, rotate_direction=rotate_direction)
                            #                     wetime = time.time()
                            #                     knterval = round(wetime - wstime, 2)
                            #                     ci = i - int(s * wr_array.shape[0] / separate_num)
                            #                     color = "31" if (self.sepVideoOut == 1 or separate_num == 1) else "32"
                            #                     self.print_progress(
                            #                         current = ci,
                            #                         total   = writingTotalNum,
                            #                         color_code = color,
                            #                         suffix = f"({knterval:.02f})sec/f"
                            #                     )
                            #                 if out_type != 0 and self.sepVideoOut != 1 : 
                            #                     self._close_video_sink(_sink_kind, _sink_obj)
                                    # break
                            # del images
                        else:
                            # === PyAV読み込み（HDR 10bit以上 or use_pyav=True） ===
                            if use_yuv_native:
                                print(f"PyAV処理 (YUV-native yuv422p10le)", inspect.currentframe().f_lineno)
                            else:
                                pyav_fmt = "rgb24" if (use_pyav and not self.is_morethan_8bit) else "rgb48le"
                                print(f"PyAV処理 (format={pyav_fmt})", inspect.currentframe().f_lineno)
                            sstime = time.time()
                            Interval=0
                            wr_arrays = wr_array[seq_read_s:seq_read_e]
                            # # === ここで前処理（1回だけ） ===
                            frame_to_indices = {} #dictionary型？
                            for local_i, wr in enumerate(wr_arrays):  # seq_read_s を引いたインデックスで保存
                                # print("事前にindiciesを作成中：",local_i)
                                for p, z in enumerate(wr[:, 1]):
                                    frame_to_indices.setdefault(z, []).append((local_i, p))
                            needed_frames = set(wr_arrays[:, :, 1].astype(int).ravel())
                            if use_yuv_native:
                                print(f"Y={img_y.shape}, Cb={img_cb.shape}, Cr={img_cr.shape}")
                            else:
                                print(images.shape)

                            # 連結ソース: クリップをまたいで z 順にフレームを取り出す。
                            # frame_index は連結全体の通し番号 (= self.data の z)。
                            for frame_index, frame in self._iter_concat_frames_pyav(
                                    int(num), int(maxz), needed_frames):

                                if use_yuv_native:
                                    # === YUV-native: プレーン直接取得（RGB変換なし） ===
                                    # 420系入力は chroma が半分の高さなので 422p10le に揃える
                                    if frame.format.name != "yuv422p10le":
                                        frame = frame.reformat(format="yuv422p10le")
                                    y_plane  = np.frombuffer(frame.planes[0], dtype=np.uint16).reshape(
                                        frame.planes[0].height, frame.planes[0].line_size // 2)[:, :frame.width]
                                    cb_plane = np.frombuffer(frame.planes[1], dtype=np.uint16).reshape(
                                        frame.planes[1].height, frame.planes[1].line_size // 2)[:, :frame.width // 2]
                                    cr_plane = np.frombuffer(frame.planes[2], dtype=np.uint16).reshape(
                                        frame.planes[2].height, frame.planes[2].line_size // 2)[:, :frame.width // 2]

                                    processed = self._process_frame_yuv(
                                        y_plane, cb_plane, cr_plane,
                                        frame_index,
                                        frame_to_indices,
                                        wr_arrays,
                                        img_y, img_cb, img_cr,
                                        slit_step=slit_step,
                                    )
                                elif use_col_rgb:
                                    # === 列先抽出RGB: 参照列だけYUV抽出→RGB変換 ===
                                    processed = self._process_frame_col_rgb(
                                        frame,
                                        frame_index,
                                        frame_to_indices,
                                        wr_arrays,
                                        images,
                                        slit_step=slit_step,
                                    )
                                else:
                                    img = frame_to_ndarray(frame, pyav_fmt,
                                                           rotation=getattr(self, "_active_rotation",
                                                                            getattr(self, "input_rotation", 0)))
                                    processed = self._process_frame(
                                        img,
                                        frame_index,
                                        frame_to_indices,
                                        wr_arrays,
                                        images,
                                        slit_step=slit_step,
                                    )
                                slitscounter += processed

                                # --- 進捗表示 ---
                                if slitscounter >= next_update:
                                    self.print_progress(
                                        current=slitscounter,
                                        total=totalslits,
                                        color_code="33",
                                        suffix=f"frame={frame_index} slits={slitscounter}/{totalslits}"
                                    )
                                    next_update += totalslits // 100

                                # --- 早期終了 ---
                                needed_frames.remove(frame_index)
                                if not needed_frames:
                                    break
                            lbstime = time.time()
                            Interval=lbstime-sstime

                    '''
                    === Rendering condition ===
                    実行条件（out_type != 0 のときのみレンダリング）:
                    1. sepVideoOut == 1 の場合 → すべての s でレンダリング（s=0も含む）または、自動的にseparate_num=1が割り当てられたケースは、ダイレクトレンダリングする
                    2. それ以外の場合:
                        - s がブロック終端 (s % sepVideoOut == sepVideoOut - 1) のときにレンダリング
                        - または s が最後の処理 (s == sep_end_num - 1) のときも必ずレンダリング
                    
                    この条件により、ブロック区切り (0-4, 5-9, 10-14...) の最後で出力され、
                    sepVideoOut == 1 の場合は全フレームを出力。
                    カスタム設定の sep_end_num に到達した場合も確実に出力される。
                    '''
                    if (out_type == 0) or stream_single or (
                        (self.sepVideoOut != 0 or separate_num == 1) and (
                            self.sepVideoOut == 1 or
                            (self.sepVideoOut > 1 and (s-sep_start_num) % self.sepVideoOut == self.sepVideoOut - 1) or
                            s == sep_end_num - 1
                        )
                    ):
                        print()
                        print("video-preference",round(Interval,2))
                        #HDR分岐
                        if self.sepVideoOut <= 0:
                            # 分割なし（通常出力）
                            print("direct video render")
                            self.out_videopath = (
                                videostr
                                + (".mov" if out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444, self.OUT_PRORES_422_SDR) else ".mp4")
                            )

                        elif self.sepVideoOut == 1:
                            # 各フレームごとに出力 (例: _sep0, _sep1, _sep2 ...)
                            print(f"separate video render (frame {s})")
                            self.out_videopath = (
                                f"{videostr}_sep{s}"
                                + (".mov" if out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444, self.OUT_PRORES_422_SDR) else ".mp4")
                            )

                        else:
                            # ブロック単位出力 (例: 0-4, 5-9, 10-14...)
                            if s % self.sepVideoOut == 0:
                                start_num = s
                                end_num = s - (self.sepVideoOut - 1)
                                print(f"Last separate video render (range {start_num}-{end_num})")
                                self.out_videopath = (
                                    f"{videostr}_sep{start_num}-{end_num}"
                                    + (".mov" if out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444, self.OUT_PRORES_422_SDR) else ".mp4")
                                )

                        w = int(wr_array.shape[1]) if self.scan_direction % 2 == 1 else eff_width
                        h = eff_height              if self.scan_direction % 2 == 1 else int(wr_array.shape[1])
                        _open_now = out_type != 0 and (
                            (self.sepVideoOut <= 0 and s == sep_start_num) or
                            self.sepVideoOut == 1 or
                            (self.sepVideoOut > 1 and s % self.sepVideoOut == 0))
                        if _open_now:
                            _sink_kind, _sink_obj = self._open_video_sink(self.out_videopath, w, h, self.outfps, out_type, use_yuv_native=use_yuv_native)
                        n_render_frames = img_y.shape[0] if use_yuv_native else images.shape[0]
                        for i in range(n_render_frames):
                            if self.sepVideoOut <= 1:
                                wstime = time.time()
                                if out_type == 0 :
                                    img_name="img/"+videostr+"_"+str(i)+"p"+self.imgtype
                                    self._save_image_with_profile(img_name, images[i])  # PNG, TIFならOK
                                else :
                                    #HDR対応
                                    if use_yuv_native:
                                        self._write_video_frame(_sink_kind, _sink_obj, (img_y[i], img_cb[i], img_cr[i]), out_type, xy_trans_out=xy_trans_out, rotate_direction=rotate_direction, use_yuv_native=True)
                                    else:
                                        self._write_video_frame(_sink_kind, _sink_obj, images[i], out_type, xy_trans_out=xy_trans_out, rotate_direction=rotate_direction)
                                gc.collect()
                                wetime = time.time()
                                knterval = round(wetime - wstime)
                                color = "31" if (self.sepVideoOut == 1 or separate_num == 1) else "32"
                                self.print_progress(
                                    current = i,
                                    total   = n_render_frames,
                                    color_code = color,
                                    suffix = f"({knterval:.02f})sec/f"
                                )
                            else:
                                # --- ブロック単位出力 (例: 0–4, 5–9, 10–14...) ---
                                wstime = time.time()
                                if out_type == 0 :
                                    img_name="img/"+videostr+"_"+str(i)+"p"+self.imgtype
                                    self._save_image_with_profile(img_name, images[i])  # PNG, TIFならOK
                                else :
                                    #HDR対応
                                    if use_yuv_native:
                                        self._write_video_frame(_sink_kind, _sink_obj, (img_y[i], img_cb[i], img_cr[i]), out_type, xy_trans_out=xy_trans_out, rotate_direction=rotate_direction, use_yuv_native=True)
                                    else:
                                        self._write_video_frame(_sink_kind, _sink_obj, images[i], out_type, xy_trans_out=xy_trans_out, rotate_direction=rotate_direction)
                                gc.collect()
                                wetime = time.time()
                                knterval = round(wetime - wstime)
                                color = "31"
                                self.print_progress(
                                    current = i,
                                    total   = n_render_frames,
                                    color_code = color,
                                    suffix = f"({knterval:.02f})sec/f"
                                )

                        if out_type != 0 and (self.sepVideoOut >= 1
                                              or s == sep_end_num - 1):
                            # sepVideoOut>=1: ブロック単位で必ずクローズ。
                            # ストリーミング (sepVideoOut<=0): 最終セグメントで
                            # だけクローズし、それまで同一シンクへ書き続ける。
                            self._close_video_sink(_sink_kind, _sink_obj)
                        print()
                    else :
                        print()
                        if self.sepVideoOut >= 2:
                            if (s-sep_start_num) % self.sepVideoOut == 0 and out_type != 0:
                                print("sep Rendering First preference",round(Interval,2))
                                start_num = s
                                end_num = s+self.sepVideoOut-1
                                print(f"separate video render (range {start_num}-{end_num})")
                                append_to_logfile("sep Rendering First")
                                self.out_videopath = (
                                    f"{videostr}_sep{start_num}-{end_num}"
                                    + (".mov" if out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444, self.OUT_PRORES_422_SDR) else ".mp4")
                                )
                                w = int(wr_array.shape[1]) if self.scan_direction % 2 == 1 else eff_width
                                h = eff_height              if self.scan_direction % 2 == 1 else int(wr_array.shape[1])
                                _sink_kind, _sink_obj = self._open_video_sink(self.out_videopath, w, h, self.outfps, out_type, use_yuv_native=use_yuv_native)
                            print("sep Rendering:",s)
                            n_render_frames_sep = img_y.shape[0] if use_yuv_native else images.shape[0]
                            for i in range(n_render_frames_sep):
                                # --- ブロック単位出力 (例: 0–4, 5–9, 10–14...) ---
                                wstime = time.time()
                                if out_type == 0 :
                                    img_name="img/"+self.ORG_NAME+"_"+str(i)+"p"+self.imgtype
                                    self._save_image_with_profile(img_name, images[i])  # PNG, TIFならHDR OK
                                else :
                                    #HDR対応
                                    if use_yuv_native:
                                        self._write_video_frame(_sink_kind, _sink_obj, (img_y[i], img_cb[i], img_cr[i]), out_type, xy_trans_out=xy_trans_out, rotate_direction=rotate_direction, use_yuv_native=True)
                                    else:
                                        self._write_video_frame(_sink_kind, _sink_obj, images[i], out_type, xy_trans_out=xy_trans_out, rotate_direction=rotate_direction)
                                gc.collect()
                                wetime = time.time()
                                knterval = round(wetime - wstime)
                                color = "31"
                                self.print_progress(
                                    current = i,
                                    total   = n_render_frames_sep,
                                    color_code = color,
                                    suffix = f"({knterval:.02f})sec/f"
                                )
                        else :
                            print("tmp file Writing",round(Interval,2))
                            # 空き容量チェック: 足りないまま np.save すると
                            # ディスクを食い潰して失速/失敗するため先に止める
                            _need = (img_y.nbytes + img_cb.nbytes + img_cr.nbytes) \
                                if use_yuv_native else images.nbytes
                            _free = shutil.disk_usage(".").free
                            if _free < _need * 1.05:
                                raise OSError(
                                    f"ディスク空き容量不足: tmp 書き出しに約 "
                                    f"{_need/1e9:.1f}GB 必要ですが空きは "
                                    f"{_free/1e9:.1f}GB です。空き容量を確保するか "
                                    f"tmp_save=False (既定) のストリーミング出力を"
                                    f"使用してください。")
                            wstime = time.time()
                            tmp_name="tmp/"+videostr+"_sep-"+str(s)
                            if use_yuv_native:
                                np.save(tmp_name + "_y", img_y)
                                np.save(tmp_name + "_cb", img_cb)
                                np.save(tmp_name + "_cr", img_cr)
                            else:
                                np.save(tmp_name,images)
                            knterval = round(time.time()-wstime,2)
                            if use_yuv_native:
                                print(f"tmp-npydata_saved(YUV) Y={img_y.shape} Cb={img_cb.shape} Cr={img_cr.shape}", knterval, "sec")
                            else:
                                print("tmp-npydata_saved",images.shape,knterval,"sec")
                                
                print("done:",s+1,"/",separate_num)
                render_rate = round((time.time()-sstime)/ ((wr_array.shape[0]/separate_num) / 30),2)
                append_to_logfile("done:"+str(s+1)+"/"+str(separate_num)+"("+str(seq_read_s+render_clip_start)+"-"+str(seq_read_e+render_clip_start)+")"+" "+str(round(time.time()-sstime,2))+"sec wrote-Slits:"+str(int(totalslits))+"("+str(round(totalslits/(wr_array.shape[0]*wr_array.shape[1])*100,2))+"%) scan-Frames:"+str(minz)+"->"+str(maxz)+" render_rate="+str(render_rate)+" memory="+str(psutil.virtual_memory().percent)+"%")
                print(psutil.virtual_memory())
                print("\r")
                if memory_report :
                    with open('memory_stats'+self.ORG_NAME+'-'+str(s+1)+'-'+str(separate_num)+'.csv', 'w', newline='') as file:
                        writer = csv.writer(file)
                        # CSV ヘッダー
                        writer.writerow([
                            'render_time','images_size','total', 'available', 'used', 'percent', 
                            'active', 'inactive', 'wired', 'free'
                        ])
                        # データの書き込み
                        writer.writerows(memory_stats)
                gc.collect()
        if self.cap != None : self.cap.release()
        if self.sepVideoOut == 0 and out_type != 0 and separate_num != 1 \
                and render_mode != 2 and not stream_single:
            print("video-preference")
            gc.collect()
            print(psutil.virtual_memory())
            #HDR分岐
            self.out_videopath = videostr + ('.mov' if out_type in (self.OUT_PRORES_422, self.OUT_PRORES_4444,  self.OUT_PRORES_422_SDR) else '.mp4')
            w = int(wr_array.shape[1]) if self.scan_direction % 2 == 1 else eff_width
            h = eff_height              if self.scan_direction % 2 == 1 else int(wr_array.shape[1])
            _sink_kind, _sink_obj = self._open_video_sink(self.out_videopath, w, h, self.outfps, out_type, use_yuv_native=use_yuv_native)
            if tmp_para_images :
                if render_mode == 0:
                    render_start=0
                    render_end=wr_array.shape[0]
                elif render_mode == 1:
                    render_start=int(sep_start_num*wr_array.shape[0]/separate_num)
                    render_end= int(sep_end_num*wr_array.shape[0]/separate_num)
                for i in range(render_start,render_end):
                    npy_path = f"tmp/{videostr}_{i}.npy"
                    last_img = np.load(npy_path)  # shape=(H,W,3)
                    # HDRコーデック系なら 8bit→16bit の持ち上げ（ファイルがuint8の場合の保険）
                    if (last_img.dtype != np.uint16 and
                        out_type in (self.OUT_H265, self.OUT_PRORES_422, self.OUT_PRORES_4444)):
                        last_img = (last_img.astype(np.uint16) * 257)
                    self._write_video_frame(
                        _sink_kind, _sink_obj,
                        last_img, out_type,
                        xy_trans_out, rotate_direction
                    )
                    del last_img
                    if not tmp_save:
                        os.remove(npy_path)
                    if tmp_save != True : os.remove("tmp/"+videostr+"_"+str(i)+".npy")
                    self.print_progress(
                        current = i,
                        total   = wr_array.shape[0],
                        color_code = "31"
                    )
            else:
                if render_mode == 0:
                    s_start = 0
                    s_end = separate_num
                elif render_mode == 1 or render_mode == 3:
                    s_start = sep_start_num
                    s_end = sep_end_num
                total_last_imagecounts=0
                for s in range(s_start,s_end):
                    gc.collect()
                    print(psutil.virtual_memory())
                    if render_mode != 3 :
                        npy_path_base_s = "tmp/"+videostr+"_sep-"+str(s)
                    else :
                        npy_path_base_s = "tmp/"+tmp_path_base+"_sep-"+str(s)
                        print("reed>>",npy_path_base_s)

                    if use_yuv_native:
                        # YUV-native: 3プレーン別ファイルを読み込み
                        last_y  = np.load(npy_path_base_s + "_y.npy", mmap_mode='r')
                        last_cb = np.load(npy_path_base_s + "_cb.npy", mmap_mode='r')
                        last_cr = np.load(npy_path_base_s + "_cr.npy", mmap_mode='r')
                        for i in range(last_y.shape[0]):
                            frame_tuple = (last_y[i], last_cb[i], last_cr[i])
                            self._write_video_frame(
                                _sink_kind, _sink_obj,
                                frame_tuple, out_type,
                                xy_trans_out, rotate_direction,
                                use_yuv_native=True
                            )
                            ci = i + total_last_imagecounts
                            self.print_progress(
                                current = ci,
                                total   = wr_array.shape[0],
                                color_code = "31"
                            )
                        total_last_imagecounts += last_y.shape[0]
                        del last_y, last_cb, last_cr
                        gc.collect()
                        if tmp_save != True:
                            for suffix in ("_y.npy", "_cb.npy", "_cr.npy"):
                                p = npy_path_base_s + suffix
                                if os.path.exists(p):
                                    os.remove(p)
                    else:
                        # mmap_mode='r' でメモリに全展開せずディスクから直接読み出す
                        npy_path = npy_path_base_s + ".npy"
                        last_images = np.load(npy_path, mmap_mode='r')
                        for i in range(last_images.shape[0]):
                            frame = last_images[i]
                            self._write_video_frame(
                                _sink_kind, _sink_obj,
                                frame, out_type,
                                xy_trans_out, rotate_direction
                            )
                            ci = i + total_last_imagecounts
                            self.print_progress(
                                current = ci,
                                total   = wr_array.shape[0],
                                color_code = "31"
                            )
                        total_last_imagecounts += last_images.shape[0]
                        del last_images
                        gc.collect()
                        if tmp_save != True : os.remove(npy_path)
            self._close_video_sink(_sink_kind, _sink_obj)
            if tmp_save != True : 
                shutil.rmtree("tmp")
        runOverTime = time.time()
        lnterval = round(runOverTime-runFirstTime,2)
        print("All Done",lnterval,"sec")
        append_to_logfile("All Done"+str(lnterval)+"sec")

