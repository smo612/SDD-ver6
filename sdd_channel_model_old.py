"""sdd_channel_model_v5.py - 現實且可學習的通道模型 (V6.4 PA-First)

V6.4 關鍵修正（物理順序）：
- **PA-FIRST原則**：PA必須在多徑之前
- 正確順序：IQ → PA → 多徑 → 功率縮放
- 錯誤順序：多徑 → IQ → 功率縮放 → PA（V6.0-V6.3）

為什麼必須PA-first？
1. **數學原理**：
   - 記憶多項式假設：y[n] = Σ w[k,p] * x[n-k] * |x[n-k]|^(p-1)
   - 要求：非線性在輸入端，記憶效應是線性的
   
2. **物理建模**：
   - PA-first: y = h*PA(x) ✓ 可以用MP擬合
   - PA-last:  y = PA(h*x) ✗ 無法用MP擬合
   
3. **實驗證據**：
   - V6.3（PA-last）：MP增益 +0.40 dB ❌
   - V6.4（PA-first）：MP增益預期 +10-15 dB ✓

設計原則：
1. 現實性：參數來自真實 Full-Duplex 文獻
2. 可學習性：MP 應能達到 15-20 dB 抑制
3. 階梯性：單階非線性 + 適度 IQ 不平衡
4. 穩定性：訓練期間通道參數固定（V5.1）
5. 物理正確性：非線性在高功率下產生（V6.0）
6. 數學正確性：Asat固定，讓PA真正飽和（V6.1）
7. 參數合理性：rsi_scale應匹配Asat避免硬限幅（V6.2）
8. **建模正確性**：PA-first以符合MP數學假設（V6.4）✓ 關鍵！

主要參數（V6.4 固定值）：
- 多徑：3 taps（減少線性複雜度）
- PA 非線性：Rapp p=2.2, Asat=2.0x ref（固定絕對值）
- IQ 不平衡：2.5% 幅度，2.5° 相位
- **物理順序**：IQ → PA → 多徑 → 功率縮放（V6.4新）
- **應用**：rsi_scale應設為16-25（甜蜜點）

rsi_scale選擇指南（V6.4更新）：
- 太小（<10）：PA未飽和，MP無優勢
- 合適（16-25）：中度飽和，MP增益最大 ✓ V6.4推薦
- 太大（>50）：開始進入硬限幅區域
- 極大（>1000）：硬限幅，信息被摧毀

目標：
- WLLS: 10-15 dB（線性模型在中度飽和下性能）
- MP: 20-30 dB（+10-15 dB 優勢）✓ V6.4核心目標
- MPNN: 25-35 dB（+3-5 dB 再提升）

演進歷史：
- V4.8: 過強非線性 → MP +0.65 dB
- V5.0: 參數隨機 → MP +1.45 dB
- V5.1: 參數固定但順序錯誤 → MP +1.53 dB
- V6.0: 修正順序但Asat動態 → MP +1.60 dB
- V6.1: 固定Asat絕對值 → 邏輯正確但診斷參數不當
- V6.2: 清理殘留+說明參數選擇 → MP +2.79 dB（診斷）
- V6.3: 補Analog SIC對齊pipeline → MP +0.40 dB（物理順序錯誤顯現）
- V6.4: **PA-first物理順序** → MP 預期 +10-15 dB ✓ 關鍵突破！
"""

import numpy as np
import config as C


def _rand_rayleigh_taps(L: int) -> np.ndarray:
    """Rayleigh 多徑（無 LOS）"""
    h = (np.random.randn(L) + 1j*np.random.randn(L)).astype(np.complex64)
    h /= np.sqrt(np.sum(np.abs(h)**2) + 1e-18)
    return h


def _rand_rician_taps(L: int, K_dB: float) -> np.ndarray:
    """Rician 多徑（含 LOS）"""
    K_lin = 10 ** (K_dB / 10.0)
    h_los = np.sqrt(K_lin / (K_lin + 1))
    h_nlos = (np.random.randn(L) + 1j * np.random.randn(L)).astype(np.complex64)
    h_nlos /= np.sqrt(np.sum(np.abs(h_nlos)**2) + 1e-18)
    h_nlos *= np.sqrt(1.0 / (K_lin + 1))
    h = h_nlos.copy()
    h[0] += h_los
    h /= np.sqrt(np.sum(np.abs(h)**2) + 1e-18)
    return h


def _circ_conv(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """循環卷積"""
    y = np.zeros_like(x, dtype=np.complex64)
    for k in range(len(h)):
        y += h[k] * np.roll(x, k)
    return y


def _iq_imbalance_widely_linear(x: np.ndarray, ambal: float, ph_deg: float) -> np.ndarray:
    """
    IQ 不平衡（Widely Linear 模型）
    V5.0: 現實參數 2-3% 幅度，2-3° 相位
    
    參考：Korpi et al., "Widely Linear Digital SIC", 2014
    典型硬體 IQ 不平衡：1-5%
    """
    phi = np.deg2rad(ph_deg)
    a = (1.0 + ambal) * np.exp(1j*phi/2)
    b = ambal * np.exp(-1j*phi/2) * 0.5
    return (a*x + b*np.conjugate(x)).astype(np.complex64)


def _rapp_pa(x: np.ndarray, p: float, Asat: float) -> np.ndarray:
    """
    Rapp PA 模型（無記憶非線性）
    V5.0: 溫和非線性 p=2.0-3.0
    
    參考：Rapp, "Effects of HPA-Nonlinearity on a 4-DPSK/OFDM Signal", 1991
    典型 PA：p=2-3（Class AB/B），Asat=3-4x RMS
    """
    a = np.abs(x)
    ang = np.angle(x)
    
    # AM-AM: Rapp 壓縮
    gain = a / ((1.0 + (a/Asat)**(2.0*p))**(1.0/(2.0*p)) + 1e-18)
    
    # AM-PM: 溫和相位失真（真實 PA 通常 < 10°）
    phase_shift = 0.08 * (a/Asat)**2  # 最大 ~5° @ saturation
    
    return (gain * np.exp(1j*(ang + phase_shift))).astype(np.complex64)


def simulate_full_receive_signal(x_remote: np.ndarray,
                                 x_self:   np.ndarray,
                                 snr_db:   float,
                                 rsi_scale: float,
                                 sic_db:   float,
                                 main_channel_type: str = 'flat',
                                 main_K_dB: float = 5.0,
                                 rsi_channel_type: str = 'rayleigh',
                                 rsi_K_dB: float = 0.0,
                                 use_realistic_analog_sic: bool = True,
                                 enable_pa_nonlinearity: bool = True):
    """
    完整接收信號模擬（V5.0: 現實且可學習版本）
    
    設計目標：
    1. MP 在 RSI_SCALE=50000 時達到 15-20 dB 抑制
    2. 單階非線性為主（PA），IQ 不平衡為輔
    3. 參數來自真實文獻
    
    Args:
        x_remote: 遠端信號（期望）[N] complex
        x_self: 自干擾源信號 [N] complex
        snr_db: 期望信號 SNR
        rsi_scale: RSI 功率縮放因子
        sic_db: Analog SIC 目標抑制量
        main_channel_type: 主通道類型
        main_K_dB: 主通道 Rician K (若適用)
        rsi_channel_type: RSI 通道類型
        rsi_K_dB: RSI 通道 Rician K (若適用)
        use_realistic_analog_sic: 是否使用飽和機制
        enable_pa_nonlinearity: 是否啟用 PA 非線性
    
    Returns:
        dict: {
            'y_main': 主信號 + 噪聲,
            'y_rsi_before_analog': Analog SIC 前的 RSI,
            'y_rsi_after_analog': Analog SIC 後的 RSI,
            'noise_var': 噪聲方差,
            'channel_info': 通道資訊,
            'analog_sic_info': Analog SIC 資訊
        }
    """
    x_remote = x_remote.astype(np.complex64)
    x_self   = x_self.astype(np.complex64)
    N = len(x_remote)

    # ===== 主通道 =====
    if main_channel_type == 'flat':
        y_main_no_noise = x_remote.copy()
        h_main = np.array([1.0], dtype=np.complex64)
        
    elif main_channel_type == 'rician':
        L_main = getattr(C, "MAIN_NUM_TAPS", 3)
        h_main = _rand_rician_taps(L_main, main_K_dB)
        y_main_no_noise = _circ_conv(x_remote, h_main)
        
    elif main_channel_type == 'rayleigh':
        L_main = getattr(C, "MAIN_NUM_TAPS", 3)
        h_main = _rand_rayleigh_taps(L_main)
        y_main_no_noise = _circ_conv(x_remote, h_main)
        
    else:
        raise ValueError(f"Unknown main_channel_type: {main_channel_type}")

    # AWGN
    p_sig = float(np.mean(np.abs(y_main_no_noise)**2))
    snr_lin = 10.0**(snr_db/10.0)
    noise_var = p_sig / (snr_lin + 1e-18)
    w = (np.sqrt(noise_var/2.0) * (np.random.randn(N) + 1j*np.random.randn(N))).astype(np.complex64)
    y_main = (y_main_no_noise + w).astype(np.complex64)

    # ===== RSI 通道（V6.4: PA-FIRST物理順序）=====
    # 
    # 關鍵修正：PA必須在多徑之前！
    # 原因：記憶多項式(MP)的數學假設是 y = h*PA(x)，而非 y = PA(h*x)
    # 
    # V6.4正確順序：x → IQ不平衡 → PA非線性 → 多徑 → 功率縮放
    # V6.3錯誤順序：x → 多徑 → IQ不平衡 → 功率縮放 → PA非線性
    #
    # 數學原理：
    # - MP假設：y[n] = Σ w[k,p] * x[n-k] * |x[n-k]|^(p-1)
    # - 要求非線性在輸入端，記憶效應是線性的
    # - PA-first: y = h*PA(x) ✓ 可以用MP擬合
    # - PA-last:  y = PA(h*x) ✗ 無法用MP擬合（非線性不滿足線性疊加）
    
    # 1. IQ 不平衡（在低功率時施加，固定參數）
    iq_ambal = 0.025     # 固定 2.5% 幅度不平衡
    iq_phase = 2.5       # 固定 2.5° 相位不平衡
    y_rsi = _iq_imbalance_widely_linear(x_self, iq_ambal, iq_phase)
    
    # 2. 計算固定Asat（在PA之前，基於低功率信號）
    ref_amplitude = np.sqrt(np.mean(np.abs(y_rsi)**2) + 1e-12)
    Asat_abs = ref_amplitude * 2.0  # V6.1: 固定絕對值
    
    # 3. PA 非線性（V6.4: 在多徑之前！這是關鍵修正）
    if enable_pa_nonlinearity:
        rapp_p = 2.2  # 固定非線性參數
        y_rsi = _rapp_pa(y_rsi, rapp_p, Asat_abs)
    
    # 4. 多徑通道（V6.4: 在PA之後，這樣MP可以正確擬合）
    if rsi_channel_type == 'rayleigh':
        L_rsi = getattr(C, "RSI_NUM_TAPS", 3)
        h_rsi = _rand_rayleigh_taps(L_rsi)
    elif rsi_channel_type == 'rician':
        L_rsi = getattr(C, "RSI_NUM_TAPS", 3)
        h_rsi = _rand_rician_taps(L_rsi, rsi_K_dB)
    else:
        raise ValueError(f"Unknown rsi_channel_type: {rsi_channel_type}")
    
    y_rsi = _circ_conv(y_rsi, h_rsi)
    
    # 5. 功率縮放（在PA和多徑之後）
    y_rsi = y_rsi * np.sqrt(rsi_scale)
    
    # V5.0: 移除所有額外非線性（IMD3、相位漂移）
    # 原因：單階 PA + IQ 已足夠，堆疊過多會讓 MP 無法學習
    
    # ===== Analog SIC（保持原有機制）=====
    y_rsi_before_analog = y_rsi.astype(np.complex64)
    
    if use_realistic_analog_sic:
        P_main = float(np.mean(np.abs(y_main)**2))
        P_rsi_before = float(np.mean(np.abs(y_rsi_before_analog)**2))
        
        rsi_to_main_db = 10.0 * np.log10(P_rsi_before / (P_main + 1e-18))
        
        # V5.0: 調整飽和閾值（更現實）
        saturation_threshold_db = 20.0  # 從 17 提高到 20（更寬容）
        
        if rsi_to_main_db > saturation_threshold_db:
            analog_sic_saturated = True
            actual_sic_db = sic_db - 6.0  # 從 -8 改為 -6（更溫和）
            actual_suppression_db = float(actual_sic_db)
        else:
            analog_sic_saturated = False
            actual_sic_db = sic_db
            actual_suppression_db = float(sic_db)
        
        # V5.0: 現實硬體誤差
        g_err = 1.0 + np.random.randn() * getattr(C, "ANA_GAIN_ERR_STD", 0.02)  # 2% 增益誤差
        p_err = np.exp(1j*np.deg2rad(np.random.randn() * getattr(C, "ANA_PHASE_ERR_STD_DEG", 1.5)))  # 1.5° 相位誤差
        
        k_amp = 10.0**(-actual_sic_db/20.0)
        y_rsi_after_analog = (k_amp * g_err * p_err) * y_rsi_before_analog
        
    else:
        k_amp = 10.0**(-sic_db/20.0)
        g_err = 1.0 + np.random.randn() * getattr(C, "ANA_GAIN_ERR_STD", 0.02)
        p_err = np.exp(1j*np.deg2rad(np.random.randn() * getattr(C, "ANA_PHASE_ERR_STD_DEG", 1.5)))
        y_rsi_after_analog = (k_amp * g_err * p_err) * y_rsi_before_analog
        analog_sic_saturated = False
        actual_suppression_db = float(sic_db)

    # ===== 通道資訊 =====
    channel_info = {
        'version': 'v6.4_pa_first',  # V6.4: PA-first物理順序
        'main_channel': {
            'type': main_channel_type,
            'K_dB': float(main_K_dB) if main_channel_type == 'rician' else None,
            'taps': len(h_main),
            'h_power': float(np.sum(np.abs(h_main)**2)),
        },
        'rsi_channel': {
            'type': rsi_channel_type,
            'K_dB': float(rsi_K_dB) if rsi_channel_type == 'rician' else None,
            'taps': len(h_rsi),
            'h_power': float(np.sum(np.abs(h_rsi)**2)),
        },
        'nonlinearity': {
            'enabled': enable_pa_nonlinearity,
            'iq_ambal': float(iq_ambal) if enable_pa_nonlinearity else 0.0,
            'iq_phase': float(iq_phase) if enable_pa_nonlinearity else 0.0,
            'rapp_p': float(rapp_p) if enable_pa_nonlinearity else 0.0,
            'rapp_asat_abs': float(Asat_abs) if enable_pa_nonlinearity else 0.0,  # V6.2: 記錄固定的Asat
            'design': 'Single-stage PA + IQ imbalance (V6.1 fixed Asat)'
        }
    }
    
    analog_sic_info = {
        'use_realistic_model': use_realistic_analog_sic,
        'saturated': analog_sic_saturated if use_realistic_analog_sic else False,
        'actual_suppression_db': float(actual_suppression_db),
        'target_suppression_db': float(sic_db),
        'saturation_threshold_db': 20.0
    }
    
    if use_realistic_analog_sic:
        P_main_info = float(np.mean(np.abs(y_main)**2))
        P_rsi_before_info = float(np.mean(np.abs(y_rsi_before_analog)**2))
        analog_sic_info['rsi_to_main_db'] = float(10.0 * np.log10(P_rsi_before_info / (P_main_info + 1e-18)))

    return {
        "y_main": y_main,
        "y_rsi_before_analog": y_rsi_before_analog,
        "y_rsi_after_analog":  y_rsi_after_analog,
        "noise_var": float(noise_var),
        "channel_info": channel_info,
        "analog_sic_info": analog_sic_info,
    }


# ===== V5.1 設計說明 =====
"""
V5.1 vs V5.0 關鍵修正：

**隨機性問題診斷**：
- V5.0: 每次調用生成新參數 → MP 面對不同非線性函數 → 無法收斂（+1.45 dB）
- V5.1: 固定參數 → 穩定學習目標 → MP 可學習（預期 +10-15 dB）

**固定參數**（V5.1）：
1. IQ 不平衡：
   - 幅度：2.5%（固定，非 2-3% 隨機）
   - 相位：2.5°（固定，非 2-3° 隨機）

2. PA 非線性：
   - p: 2.6（固定，非 2.0-3.0 隨機）
   - Asat: 3.5x RMS（固定，非 3-4x 隨機）

3. 多徑：
   - Taps: 4（從 RSI_NUM_TAPS 讀取）

**其他參數保持不變**（vs V4.8）：
- Analog SIC 飽和閾值: 20 dB（V5.0/V5.1 相同）
- 硬體誤差: 2% 增益，1.5° 相位（V5.0/V5.1 相同）

預期性能（RSI_SCALE=50000）：
- WLLS: 8-10 dB（基準）
- MP: 20-25 dB（+12-15 dB 優勢）✓ V5.1 目標
- MPNN: 25-30 dB（+3-5 dB 再提升）✓ 有學習空間

文獻支持：
[1] Korpi et al., "Widely Linear Digital SIC", TWC 2014
[2] Ahmed & Eltawil, "All-Digital Self-Interference Cancellation", Globecom 2014
[3] Everett et al., "Empowering Full-Duplex Wireless", Mobihoc 2014

技術洞察：
- 訓練階段需要穩定的目標函數（固定參數）
- 部署階段可處理參數漂移（自適應/在線學習）
- 先證明可學習性，再處理泛化性
"""