# svc_api.py
import os
os.environ['HF_HUB_CACHE'] = './checkpoints/hf_cache'
import socket
import warnings
warnings.simplefilter('ignore')  # 抑制第三方库的警告输出

import threading
import tempfile
import time
import numpy as np
import torch
import torchaudio
import librosa
import yaml
from fastapi import FastAPI, BackgroundTasks, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
import uvicorn
import shutil

# ========== 导入原项目必要模块 ==========
# 以下模块需根据实际目录结构调整导入路径
from modules.commons import *
from modules.rmvpe import RMVPE
from modules.campplus.DTDNN import CAMPPlus
from modules.audio import mel_spectrogram
from hf_utils import load_custom_model_from_hf, _local_files_only
from transformers import AutoFeatureExtractor, WhisperModel

class SVCService:
    """
    Seed-VC 声音转换服务类
    在服务启动时加载所有模型，后续请求复用，大幅减少单次推理耗时
    """
    def __init__(self):
        """
        初始化时读取环境变量确定模型配置，并加载所有组件
        环境变量（可覆盖）：
            SVC_F0_CONDITION  : 是否启用 F0 条件（歌声转换），默认 True
            SVC_CHECKPOINT    : 自定义 checkpoint 路径，默认 None（自动从 HuggingFace 下载）
            SVC_CONFIG        : 自定义配置文件路径，默认 None
            SVC_FP16          : 是否使用半精度加速，默认 True
        """
        # 从环境变量读取配置，设置默认值
        self.f0_condition = os.getenv("SVC_F0_CONDITION", "True").lower() == "true"
        self.checkpoint = os.getenv("SVC_CHECKPOINT", None)
        self.config = os.getenv("SVC_CONFIG", None)
        self.fp16 = os.getenv("SVC_FP16", "True").lower() == "true"

        # 设备选择
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        print(f"Using device: {self.device}")
        # 线程锁，防止并发请求导致 GPU 资源冲突
        self.lock = threading.Lock()

        # 加载模型
        self._load_models()

    def _load_models(self):
        """加载 DiT 模型、语义特征提取器、F0 提取器、声码器、说话人编码器等"""
        fp16 = self.fp16

        # ---------- 1. 确定 DiT 模型路径 ----------
        if not self.f0_condition:
            # 不使用 F0 条件（普通语音转换） -> 使用 small_wavenet 版本
            if self.checkpoint is None:
                dit_checkpoint_path, dit_config_path = load_custom_model_from_hf(
                    "Plachta/Seed-VC",
                    "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
                    "config_dit_mel_seed_uvit_whisper_small_wavenet.yml"
                )
            elif self.checkpoint == "seed-uvit-whisper-base":
                # 若指定为 base 版本，使用本地预置路径（需确保文件存在）
                dit_checkpoint_path = "./checkpoints/models--Plachta--Seed-VC/snapshots/257283f9f41585055e8f858fba4fd044e5caed6e/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth"
                dit_config_path = "./checkpoints/models--Plachta--Seed-VC/snapshots/257283f9f41585055e8f858fba4fd044e5caed6e/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
            else:
                dit_checkpoint_path = self.checkpoint
                dit_config_path = self.config
            f0_fn = None
        else:
            # 使用 F0 条件（歌声转换） -> 使用 base_f0 版本
            if self.checkpoint is None:
                dit_checkpoint_path, dit_config_path = load_custom_model_from_hf(
                    "Plachta/Seed-VC",
                    "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
                    "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
                )
            elif self.checkpoint == "seed-uvit-whisper-base":
                dit_checkpoint_path = "./checkpoints/models--Plachta--Seed-VC/snapshots/257283f9f41585055e8f858fba4fd044e5caed6e/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth"
                dit_config_path = "./checkpoints/models--Plachta--Seed-VC/snapshots/257283f9f41585055e8f858fba4fd044e5caed6e/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
            else:
                dit_checkpoint_path = self.checkpoint
                dit_config_path = self.config

            # 加载 RMVPE 音高提取器
            model_path = load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)
            f0_extractor = RMVPE(model_path, is_half=False, device=self.device)
            f0_fn = f0_extractor.infer_from_audio

        print(f"Loading DiT model from: {dit_checkpoint_path}")
        print(f"Config from: {dit_config_path}")

        # ---------- 2. 加载 DiT 主模型 ----------
        config = yaml.safe_load(open(dit_config_path, "r"))
        model_params = recursive_munch(config["model_params"])
        model_params.dit_type = 'DiT'
        model = build_model(model_params, stage="DiT")

        # 加载权重
        model, _, _, _ = load_checkpoint(
            model, None, dit_checkpoint_path,
            load_only_params=True, ignore_modules=[], is_distributed=False
        )
        for key in model:
            model[key].eval()
            model[key].to(self.device)
        # 设置 CFM 的缓存，提升推理速度
        model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

        # ---------- 3. 加载说话人编码器 CAMPPlus ----------
        campplus_ckpt_path = load_custom_model_from_hf(
            "funasr/campplus", "campplus_cn_common.bin", config_filename=None
        )
        campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
        campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
        campplus_model.eval().to(self.device)

        # ---------- 4. 加载声码器 ----------
        vocoder_type = model_params.vocoder.type
        print(f"vocoder_type1:{vocoder_type}")
        if vocoder_type == 'bigvgan':
            from modules.bigvgan import bigvgan
            bigvgan_name = model_params.vocoder.name
            bigvgan_model = bigvgan.BigVGAN.from_pretrained(
                bigvgan_name,
                use_cuda_kernel=False,
                cache_dir="./checkpoints/hf_cache",
                local_files_only=_local_files_only(),
            )
            bigvgan_model.remove_weight_norm()
            bigvgan_model = bigvgan_model.eval().to(self.device)
            vocoder_fn = bigvgan_model
            print(f"vocoder_type2:{vocoder_type}")
        elif vocoder_type == 'hifigan':
            from modules.hifigan.generator import HiFTGenerator
            from modules.hifigan.f0_predictor import ConvRNNF0Predictor
            hift_config = yaml.safe_load(open('configs/hifigan.yml', 'r'))
            hift_gen = HiFTGenerator(**hift_config['hift'], f0_predictor=ConvRNNF0Predictor(**hift_config['f0_predictor']))
            hift_path = load_custom_model_from_hf("FunAudioLLM/CosyVoice-300M", 'hift.pt', None)
            hift_gen.load_state_dict(torch.load(hift_path, map_location='cpu'))
            hift_gen.eval().to(self.device)
            vocoder_fn = hift_gen
        elif vocoder_type == "vocos":
            vocos_config = yaml.safe_load(open(model_params.vocoder.vocos.config, 'r'))
            vocos_path = model_params.vocoder.vocos.path
            vocos_model_params = recursive_munch(vocos_config['model_params'])
            vocos = build_model(vocos_model_params, stage='mel_vocos')
            vocos, _, _, _ = load_checkpoint(vocos, None, vocos_path,
                                             load_only_params=True, ignore_modules=[], is_distributed=False)
            _ = [vocos[key].eval().to(self.device) for key in vocos]
            vocoder_fn = vocos.decoder
        else:
            raise ValueError(f"Unknown vocoder type: {vocoder_type}")

        # ---------- 5. 加载语义特征提取器 ----------
        speech_tokenizer_type = model_params.speech_tokenizer.type
        if speech_tokenizer_type == 'whisper':
            whisper_name = model_params.speech_tokenizer.name
            whisper_model = WhisperModel.from_pretrained(
                whisper_name,
                torch_dtype=torch.float16,
                cache_dir="./checkpoints/hf_cache",
                local_files_only=_local_files_only(),
            ).to(self.device)
            del whisper_model.decoder  # 只使用 encoder
            whisper_feature_extractor = AutoFeatureExtractor.from_pretrained(
                whisper_name,
                cache_dir="./checkpoints/hf_cache",
                local_files_only=_local_files_only(),
            )

            def semantic_fn(waves_16k):
                # waves_16k: (1, T)  float tensor
                inputs = whisper_feature_extractor(
                    [waves_16k.squeeze(0).cpu().numpy()],
                    return_tensors="pt", return_attention_mask=True
                )
                input_features = whisper_model._mask_input_features(
                    inputs.input_features, attention_mask=inputs.attention_mask
                ).to(self.device)
                with torch.no_grad():
                    outputs = whisper_model.encoder(
                        input_features.to(whisper_model.encoder.dtype),
                        head_mask=None, output_attentions=False, output_hidden_states=False, return_dict=True
                    )
                S = outputs.last_hidden_state.to(torch.float32)
                # 长度对齐：Whisper 的帧率约为 320 采样点/帧
                S = S[:, :waves_16k.size(-1) // 320 + 1]
                return S
        elif speech_tokenizer_type == 'cnhubert':
            from transformers import Wav2Vec2FeatureExtractor, HubertModel
            hubert_model_name = config['model_params']['speech_tokenizer']['name']
            hubert_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
                hubert_model_name,
                cache_dir="./checkpoints/hf_cache",
                local_files_only=_local_files_only(),
            )
            hubert_model = HubertModel.from_pretrained(
                hubert_model_name,
                cache_dir="./checkpoints/hf_cache",
                local_files_only=_local_files_only(),
            ).to(self.device).eval().half()

            def semantic_fn(waves_16k):
                audio_list = [waves_16k[bib].cpu().numpy() for bib in range(len(waves_16k))]
                inputs = hubert_feature_extractor(
                    audio_list,
                    return_tensors="pt", return_attention_mask=True, padding=True, sampling_rate=16000
                ).to(self.device)
                with torch.no_grad():
                    outputs = hubert_model(inputs.input_values.half())
                return outputs.last_hidden_state.float()
        elif speech_tokenizer_type == 'xlsr':
            from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
            model_name = config['model_params']['speech_tokenizer']['name']
            output_layer = config['model_params']['speech_tokenizer']['output_layer']
            wav2vec_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
                model_name,
                cache_dir="./checkpoints/hf_cache",
                local_files_only=_local_files_only(),
            )
            wav2vec_model = Wav2Vec2Model.from_pretrained(
                model_name,
                cache_dir="./checkpoints/hf_cache",
                local_files_only=_local_files_only(),
            ).to(self.device).eval().half()
            wav2vec_model.encoder.layers = wav2vec_model.encoder.layers[:output_layer]

            def semantic_fn(waves_16k):
                audio_list = [waves_16k[bib].cpu().numpy() for bib in range(len(waves_16k))]
                inputs = wav2vec_feature_extractor(
                    audio_list,
                    return_tensors="pt", return_attention_mask=True, padding=True, sampling_rate=16000
                ).to(self.device)
                with torch.no_grad():
                    outputs = wav2vec_model(inputs.input_values.half())
                return outputs.last_hidden_state.float()
        else:
            raise ValueError(f"Unknown speech tokenizer type: {speech_tokenizer_type}")

        # ---------- 6. Mel 提取函数 ----------
        mel_fn_args = {
            "n_fft": config['preprocess_params']['spect_params']['n_fft'],
            "win_size": config['preprocess_params']['spect_params']['win_length'],
            "hop_size": config['preprocess_params']['spect_params']['hop_length'],
            "num_mels": config['preprocess_params']['spect_params']['n_mels'],
            "sampling_rate": config['preprocess_params']['sr'],
            "fmin": config['preprocess_params']['spect_params'].get('fmin', 0),
            "fmax": None if config['preprocess_params']['spect_params'].get('fmax', "None") == "None" else 8000,
            "center": False
        }
        to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)

        # 保存所有组件为实例变量
        self.model = model
        self.semantic_fn = semantic_fn
        self.f0_fn = f0_fn
        self.vocoder_fn = vocoder_fn
        self.campplus_model = campplus_model
        self.to_mel = to_mel
        self.mel_fn_args = mel_fn_args
        self.sr = mel_fn_args['sampling_rate']
        self.hop_length = mel_fn_args['hop_size']

    @torch.no_grad()
    def convert(self, source_path: str, target_path: str,
                diffusion_steps: int = 30,
                length_adjust: float = 1.0,
                inference_cfg_rate: float = 0.7,
                auto_f0_adjust: bool = False,
                semi_tone_shift: int = 0):
        """
        执行声音转换
        参数与原脚本保持一致，详细含义见原项目文档
        返回 (音频张量, 采样率)
        """
        with self.lock:  # 防止并发时 GPU 内存冲突
            sr = self.sr
            # 加载音频
            source_audio, _ = librosa.load(source_path, sr=sr)
            ref_audio, _ = librosa.load(target_path, sr=sr)
            source_audio = torch.tensor(source_audio).unsqueeze(0).float().to(self.device)
            ref_audio = torch.tensor(ref_audio[:sr * 25]).unsqueeze(0).float().to(self.device)  # 限制参考音频最长 25 秒

            time_start = time.time()

            # ---------- 1. 提取语义特征 ----------
            converted_waves_16k = torchaudio.functional.resample(source_audio, sr, 16000)
            if converted_waves_16k.size(-1) <= 16000 * 30:
                S_alt = self.semantic_fn(converted_waves_16k)
            else:
                # 长音频分块处理
                overlapping_time = 5  # 重叠 5 秒
                S_alt_list = []
                buffer = None
                traversed_time = 0
                while traversed_time < converted_waves_16k.size(-1):
                    if buffer is None:
                        chunk = converted_waves_16k[:, traversed_time:traversed_time + 16000 * 30]
                    else:
                        chunk = torch.cat([
                            buffer,
                            converted_waves_16k[:, traversed_time:traversed_time + 16000 * (30 - overlapping_time)]
                        ], dim=-1)
                    S_alt = self.semantic_fn(chunk)
                    if traversed_time == 0:
                        S_alt_list.append(S_alt)
                    else:
                        S_alt_list.append(S_alt[:, 50 * overlapping_time:])  # 50 是 whisper 帧率系数
                    buffer = chunk[:, -16000 * overlapping_time:]
                    traversed_time += 30 * 16000 if traversed_time == 0 else chunk.size(-1) - 16000 * overlapping_time
                S_alt = torch.cat(S_alt_list, dim=1)

            # 参考音频语义特征
            ori_waves_16k = torchaudio.functional.resample(ref_audio, sr, 16000)
            S_ori = self.semantic_fn(ori_waves_16k)

            # ---------- 2. 提取 Mel 频谱 ----------
            mel = self.to_mel(source_audio.float())
            mel2 = self.to_mel(ref_audio.float())

            target_lengths = torch.LongTensor([int(mel.size(2) * length_adjust)]).to(mel.device)
            target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)

            # ---------- 3. 说话人嵌入 ----------
            feat2 = torchaudio.compliance.kaldi.fbank(
                ori_waves_16k, num_mel_bins=80, dither=0, sample_frequency=16000
            )
            feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
            style2 = self.campplus_model(feat2.unsqueeze(0))

            # ---------- 4. F0 处理（如果需要） ----------
            if self.f0_condition:
                F0_ori = self.f0_fn(ori_waves_16k[0], thred=0.03)
                F0_alt = self.f0_fn(converted_waves_16k[0], thred=0.03)
                F0_ori = torch.from_numpy(F0_ori).to(self.device)[None]
                F0_alt = torch.from_numpy(F0_alt).to(self.device)[None]

                voiced_F0_ori = F0_ori[F0_ori > 1]
                voiced_F0_alt = F0_alt[F0_alt > 1]

                log_f0_alt = torch.log(F0_alt + 1e-5)
                voiced_log_f0_ori = torch.log(voiced_F0_ori + 1e-5)
                voiced_log_f0_alt = torch.log(voiced_F0_alt + 1e-5)

                median_log_f0_ori = torch.median(voiced_log_f0_ori)
                median_log_f0_alt = torch.median(voiced_log_f0_alt)

                shifted_log_f0_alt = log_f0_alt.clone()
                if auto_f0_adjust:
                    shifted_log_f0_alt[F0_alt > 1] = log_f0_alt[F0_alt > 1] - median_log_f0_alt + median_log_f0_ori
                shifted_f0_alt = torch.exp(shifted_log_f0_alt)
                if semi_tone_shift != 0:
                    shifted_f0_alt[F0_alt > 1] = self._adjust_f0_semitones(shifted_f0_alt[F0_alt > 1], semi_tone_shift)
            else:
                F0_ori = None
                shifted_f0_alt = None

            # ---------- 5. 长度规整 ----------
            cond, _, _, _, _ = self.model.length_regulator(S_alt, ylens=target_lengths, n_quantizers=3, f0=shifted_f0_alt)
            prompt_condition, _, _, _, _ = self.model.length_regulator(S_ori, ylens=target2_lengths, n_quantizers=3, f0=F0_ori)

            # ---------- 6. 分块生成（支持长音频流式） ----------
            max_context_window = self.sr // self.hop_length * 30
            max_source_window = max_context_window - mel2.size(2)
            overlap_frame_len = 16
            overlap_wave_len = overlap_frame_len * self.hop_length

            processed_frames = 0
            generated_wave_chunks = []
            while processed_frames < cond.size(1):
                chunk_cond = cond[:, processed_frames:processed_frames + max_source_window]
                is_last_chunk = processed_frames + max_source_window >= cond.size(1)
                cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)

                with torch.autocast(device_type=self.device.type, dtype=torch.float16 if self.fp16 else torch.float32):
                    vc_target = self.model.cfm.inference(
                        cat_condition,
                        torch.LongTensor([cat_condition.size(1)]).to(mel2.device),
                        mel2, style2, None, diffusion_steps, inference_cfg_rate
                    )
                    vc_target = vc_target[:, :, mel2.size(-1):]

                vc_wave = self.vocoder_fn(vc_target.float()).squeeze()[None, :]

                if processed_frames == 0:
                    if is_last_chunk:
                        output_wave = vc_wave[0].cpu().numpy()
                        generated_wave_chunks.append(output_wave)
                        break
                    output_wave = vc_wave[0, :-overlap_wave_len].cpu().numpy()
                    generated_wave_chunks.append(output_wave)
                    previous_chunk = vc_wave[0, -overlap_wave_len:]
                    processed_frames += vc_target.size(2) - overlap_frame_len
                elif is_last_chunk:
                    output_wave = self._crossfade(previous_chunk.cpu().numpy(), vc_wave[0].cpu().numpy(), overlap_wave_len)
                    generated_wave_chunks.append(output_wave)
                    processed_frames += vc_target.size(2) - overlap_frame_len
                    break
                else:
                    output_wave = self._crossfade(previous_chunk.cpu().numpy(), vc_wave[0, :-overlap_wave_len].cpu().numpy(), overlap_wave_len)
                    generated_wave_chunks.append(output_wave)
                    previous_chunk = vc_wave[0, -overlap_wave_len:]
                    processed_frames += vc_target.size(2) - overlap_frame_len

            vc_wave = torch.tensor(np.concatenate(generated_wave_chunks))[None, :].float()
            time_end = time.time()
            print(f"RTF: {(time_end - time_start) / vc_wave.size(-1) * sr}")

            return vc_wave.cpu(), sr

    @staticmethod
    def _adjust_f0_semitones(f0_sequence, n_semitones):
        """按半音调整音高"""
        return f0_sequence * (2 ** (n_semitones / 12))

    @staticmethod
    def _crossfade(chunk1, chunk2, overlap):
        """交叉淡化拼接两个音频片段"""
        fade_out = np.cos(np.linspace(0, np.pi/2, overlap)) ** 2
        fade_in = np.cos(np.linspace(np.pi/2, 0, overlap)) ** 2
        if len(chunk2) < overlap:
            chunk2[:overlap] = chunk2[:overlap] * fade_in[:len(chunk2)] + (chunk1[-overlap:] * fade_out)[:len(chunk2)]
        else:
            chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
        return chunk2


# ========== FastAPI 应用 ==========
app = FastAPI(title="Seed-VC Voice Conversion API")
svc_service = None

@app.on_event("startup")
async def startup_event():
    """服务启动时加载模型"""
    global svc_service
    svc_service = SVCService()
    print("Service started. Models loaded.")

@app.get("/", include_in_schema=False)
async def root():
    """根路径重定向到交互式文档页，避免 404"""
    return RedirectResponse(url="/docs")

@app.post("/convert")
async def convert(
    background_tasks: BackgroundTasks,   # 必需参数放在默认参数前面
    source_file: UploadFile = File(...),
    target_file: UploadFile = File(...),
    diffusion_steps: int = Form(30),
    length_adjust: float = Form(1.0),
    inference_cfg_rate: float = Form(0.7),
    auto_f0_adjust: bool = Form(False),
    semi_tone_shift: int = Form(0),
):
    """
    接收源音频和参考音频，返回转换后的音频文件
    """
    # 保存上传的文件到临时目录
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_source:
        shutil.copyfileobj(source_file.file, tmp_source)
        source_path = tmp_source.name

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_target:
        shutil.copyfileobj(target_file.file, tmp_target)
        target_path = tmp_target.name

    output_path = None  # 初始化，确保异常时可用
    try:
        # 执行转换（注意：此处调用 svc_service.convert 可能耗时较长）
        vc_wave, sr = svc_service.convert(
            source_path, target_path,
            diffusion_steps=diffusion_steps,
            length_adjust=length_adjust,
            inference_cfg_rate=inference_cfg_rate,
            auto_f0_adjust=auto_f0_adjust,
            semi_tone_shift=semi_tone_shift
        )

        # 将转换结果保存到临时文件
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_output:
            output_path = tmp_output.name
        torchaudio.save(output_path, vc_wave, sr)

        # 添加后台任务，在响应发送完成后删除临时文件
        background_tasks.add_task(os.unlink, source_path)
        background_tasks.add_task(os.unlink, target_path)
        background_tasks.add_task(os.unlink, output_path)

        return FileResponse(output_path, media_type="audio/wav", filename="converted.wav")
    except Exception as e:
        # 如果发生异常，立即清理临时文件
        for path in [source_path, target_path]:
            try:
                os.unlink(path)
            except:
                pass
        if output_path:
            try:
                os.unlink(output_path)
            except:
                pass
        raise HTTPException(status_code=500, detail=str(e))

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return '127.0.0.1'

if __name__ == "__main__":
    local_ip = get_local_ip()
    port = int(os.getenv("PORT", "8116"))
    print(f"Seed-VC API 服务已启动")
    print(f"本地访问: http://127.0.0.1:{port}")
    print(f"远程访问: http://{local_ip}:{port}")
    print("按 Ctrl+C 停止服务")
    uvicorn.run(app, host="0.0.0.0", port=port)