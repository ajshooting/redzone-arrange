import os
import glob
import librosa
import librosa.display
import pretty_midi
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# --- 1. 設定 ---
AUDIO_PATH = '/content/YOUKAIZONE駄天 [2tEgmvJ7vJM].mp3'
MIDI_DIR = '/content/ZONES_midi/'
SR = 22050
HOP_LENGTH = 512
CHROMA_FS = SR / HOP_LENGTH 

# ここは4以上にすると精度が落ちる。3くらいがベスト。1,2だと精度悪くなることが多い
TOP_K_PITCHES = 3

# --- 2. 関数定義 ---
def filter_top_k_chroma(chroma, k=5):
    """上位K個のピッチだけを残し、残りを0にする"""
    filtered_chroma = np.zeros_like(chroma)
    for t in range(chroma.shape[1]):
        frame = chroma[:, t]
        top_k_indices = np.argsort(frame)[-k:]
        filtered_chroma[top_k_indices, t] = frame[top_k_indices]
    return filtered_chroma

def get_midi_chroma_optimized(midi_path, fs):
    """MIDIからクロマを抽出（アルペジオを除外）"""
    try:
        midi_data = pretty_midi.PrettyMIDI(midi_path)
        
        # 1. まずドラムトラックがあれば削除
        for inst in reversed(midi_data.instruments):
            if inst.is_drum:
                midi_data.instruments.remove(inst)

        # 上から「0:メロディ, 1:和音, 2:アルペジオ, 3:ベース」です
        # アルペジオはなくすと精度が落ちた(誤差率は小さくなるが、1位2位の差が縮んでしまった)
        # if len(midi_data.instruments) >= 4:
            # del midi_data.instruments[2]
        # めろでぃだけにしても、kを幾つにしても精度は落ちた
        #if len(midi_data.instruments) > 1:
        #    del midi_data.instruments[1:]
                
        if len(midi_data.instruments) == 0:
            return None

        beats = midi_data.get_beats()
        trim_time = beats[4] if len(beats) >= 5 else 0.0
        
        chroma = midi_data.get_chroma(fs=fs)
        
        trim_frames = int(trim_time * fs)
        if trim_frames < chroma.shape[1]:
            chroma = chroma[:, trim_frames:]
        else:
            return None

        chroma_max = chroma.max(axis=0)
        chroma_max[chroma_max == 0] = 1 
        chroma = chroma / chroma_max

        return chroma
        
    except Exception as e:
        print(f"\n   [{os.path.basename(midi_path)}] 読み込みエラー: {e}")
        return None

# calculate_dtw_score関数はそのまま使用
def calculate_dtw_score(chroma_audio, chroma_midi):
    best_score = np.inf
    best_shift = 0
    best_D = None
    best_wp = None
    best_is_audio_x = True

    step_sizes = np.array([[1, 1], [1, 2], [2, 1]])
    step_weights = np.array([0.0, 0.1, 0.1])
    shift_range = [-3, -2, -1, 0, 1, 2, 3]

    for shift in shift_range:
        roll_val = shift % 12
        shifted_chroma_midi = np.roll(chroma_midi, roll_val, axis=0)

        if chroma_audio.shape[1] <= shifted_chroma_midi.shape[1]:
            X = chroma_audio
            Y = shifted_chroma_midi
            is_audio_x = True
        else:
            X = shifted_chroma_midi
            Y = chroma_audio
            is_audio_x = False

        try:
            D, wp = librosa.sequence.dtw(X=X, Y=Y, metric='cosine', subseq=True,
                                         step_sizes_sigma=step_sizes,
                                         weights_add=step_weights)

            match_score = np.nanmin(D[-1, :])
            normalized_score = match_score / len(wp)

            if normalized_score < best_score:
                best_score = normalized_score
                best_shift = shift
                best_D = D
                best_wp = wp
                best_is_audio_x = is_audio_x
        except Exception as e:
            continue

    return best_score, best_shift, best_D, best_wp, best_is_audio_x

# --- 3. メイン処理 ---
print(">>> クエリ音声の解析中...")

y_audio, _ = librosa.load(AUDIO_PATH, sr=SR)
y_harmonic, _ = librosa.effects.hpss(y_audio)

print(">>> 音声からCQTクロマを抽出し、マスキング(Top-5)中...")
chroma_audio = librosa.feature.chroma_cqt(y=y_harmonic, sr=SR, hop_length=HOP_LENGTH)
chroma_audio = np.nan_to_num(chroma_audio, nan=0.0)

# フィルタリング
chroma_audio = filter_top_k_chroma(chroma_audio, k=TOP_K_PITCHES)

# 正規化
chroma_a_max = chroma_audio.max(axis=0)
chroma_a_max[chroma_a_max == 0] = 1
chroma_audio = chroma_audio / chroma_a_max

midi_files = glob.glob(os.path.join(MIDI_DIR, '*.mid'))
results = {}

print(f"\n>>> 候補となるMIDIファイル {len(midi_files)}件 との照合を開始します\n")

for midi_file in midi_files:
    file_name = os.path.basename(midi_file)
    print(f"[{file_name}] を処理中...", end="", flush=True)

    # 【変更】最適化された関数を呼び出し
    chroma_midi = get_midi_chroma_optimized(midi_file, CHROMA_FS)
    if chroma_midi is None:
        print(" スキップ (有効なデータなし)")
        continue

    score, shift, D, wp, is_audio_x = calculate_dtw_score(chroma_audio, chroma_midi)

    results[file_name] = {
        'score': score,
        'shift': shift
        # メモリ節約のため、Dとwpの保存は省略（上位の可視化をしない場合は不要）
    }

    shift_str = f"+{shift}" if shift > 0 else str(shift)

    if score == np.inf:
        print(f" 距離スコア: 測定不能 (inf)")
    else:
        print(f" 距離スコア: {score:.4f} (ピッチ: {shift_str}半音)")

# --- 4. 最終結果の出力 ---
if results:
    valid_results = {k: v for k, v in results.items() if v['score'] != np.inf}
    sorted_results = sorted(valid_results.items(), key=lambda item: item[1]['score'])

    print("\n==================================================")
    print("🏆 判定結果トップ10 🏆")
    for i, (name, data) in enumerate(sorted_results[:10]):
        s = data['shift']
        s_str = f"+{s}" if s > 0 else str(s)
        print(f" {i+1}位: {name}")
        print(f"      スコア: {data['score']:.4f} / ピッチ: {s_str}半音")
    print("==================================================")