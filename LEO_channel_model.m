function [t, h_total, h_small, L_large_dB, fd] = leo_channel_model(varargin)
% LEO_channel_model: generate time-varying narrowband LEO channel h(t)
% Returns:
%   t           : time vector (s)
%   h_total     : total complex baseband channel h(t) (includes large & small scale)
%   h_small     : small-scale complex fading component (unit power before path loss)
%   L_large_dB  : large-scale loss in dB (per-sample)
%   fd          : instantaneous Doppler in Hz (per-sample)
%
% Optional name-value args:
%   'fc'        : carrier frequency (Hz), default 10e9
%   'h'         : satellite altitude (m), default 400e3
%   'vsat'      : satellite speed (m/s), default 7600
%   'T'         : total simulation time (s), default 200
%   'Nsamples'  : number of time samples, default 2000
%   'useShadow' : true/false for shadowed-Rician LOS amplitude (default true)
%   'K_table'   : struct with fields elev_km & K_linear to override default table
%
% Example:
%   [t,h,LdB] = LEO_channel_model('T',120,'Nsamples',3000);

% ---------------------------
% default parameters
p.fc = 10e9;
p.c  = 299792458;
p.Re = 6371e3;
p.h  = 400e3;
p.vsat = 7600;
p.L_hd = 1.5; p.L_fx = 1.5;
T = 200;
Ns = 2000;
useShadow = true;

% parse optional args
for k=1:2:length(varargin)
    switch lower(varargin{k})
        case 'fc', p.fc = varargin{k+1};
        case 'h',  p.h  = varargin{k+1};
        case 'vsat', p.vsat = varargin{k+1};
        case 't', T = varargin{k+1};
        case 'nsamples', Ns = varargin{k+1};
        case 'useshadow', useShadow = varargin{k+1};
        case 'k_table', Ktab = varargin{k+1};
        otherwise, error('Unknown option %s', varargin{k});
    end
end

% ---------------------------
% time and elevation mapping
t = linspace(0, T, Ns).';                % column vector time samples
% We map time -> "elevation position along pass (km)" linearly (simple pass model).
% Center of pass corresponds to max elevation; user can replace with ephemeris.
elev_km_min = 0.005;
elev_km_max = p.h/1e3;                   % up to satellite altitude in km as proxy
elev_km_time = linspace(elev_km_min, elev_km_max, Ns).';  % per-sample elevation axis (km)
alpha_deg_time = asind( min(elev_km_time, p.h/1e3) ./ (p.h/1e3) ); % approx elevation angle (deg)

% ---------------------------
% instantaneous slant range r(t) and FSPL
% use spherical geometry approx: for moderate accuracy use r = sqrt((Re+h)^2 + Re^2 - 2*Re*(Re+h)*cos(pi/2+el))
% But simpler near-vertical: r = p.h ./ sin(el) ; handle small el by min cutoff
el_rad = deg2rad(alpha_deg_time);
% safer slant range using spherical law of cosines:
Re = p.Re; h_s = p.h;
% compute central angle between satellite and ground point: gamma = pi/2 - el
gamma = pi/2 - el_rad;
r = sqrt( (Re + h_s).^2 + Re.^2 - 2*Re*(Re + h_s).*cos(gamma) );  % meters

lambda = p.c / p.fc;
fspl_dB = 20*log10(4*pi*r ./ lambda);   % FSPL in dB

% add fixed hardware/atmospheric losses
L_large_dB = fspl_dB + p.L_hd + p.L_fx;   % per-sample large-scale loss (dB)

% ---------------------------
% Doppler per sample (3GPP-ish formula used)
% fd(t) = (v_sat / c) * (Re/(Re+h)) * cos(elev) * fc
fd = (p.vsat / p.c) .* (p.Re ./ (p.Re + p.h)) .* cosd(alpha_deg_time) .* p.fc;  % instantaneous Doppler (Hz)

% integrate Doppler into phase phi(t) = 2*pi * integral_0^t fd(tau) dtau
phi = 2*pi * cumtrapz(t, fd);   % phase in radians

% ---------------------------
% K-factor interpolation table (from paper Table II)
% Default table (elev_km_table vs linear K) -- user can override via Ktab argument
if exist('Ktab','var')
    elev_km_table = Ktab.elev_km;
    K_table_lin = Ktab.K_linear;
else
    elev_km_table = [0.005 0.5 5 50 136 264 330 371 400];
    K_table_lin = [0.007 0.11 2.26 52.94 210.36 53.50 168.73 82.21 142.79];
end
Klin_time = interp1(elev_km_table, K_table_lin, elev_km_time, 'linear', 'extrap');

% treat very high elevation as "pure LOS" region (paper indicates some points are LOS-only)
isLOSonly = alpha_deg_time > 75;   % boolean per sample (adjust threshold as needed)

% ---------------------------
% generate slow shadowing for LOS amplitude if requested (log-normal, slow varying)
if useShadow
    % shadow std in dB (choose scenario dependent; urban ~ 3-6 dB)
    sigma_shd_dB = 3;   % adjust per scenario
    % generate slow-varying Gaussian and lowpass filter to create correlation
    rng('shuffle');
    shd_samples = sigma_shd_dB * randn(Ns,1);   % dB sample
    % smooth with moving average over coarse window to make it slow (e.g., 1% of Ns)
    smooth_win = max(3, round(Ns*0.01));
    shd_smooth = movmean(shd_samples, smooth_win);
    shd_lin = 10.^(shd_smooth/20);   % linear amplitude factor
else
    shd_lin = ones(Ns,1);
end

% ---------------------------
% small-scale fading per sample: shadowed-Rician if LOS, otherwise Rayleigh-like
% We'll generate unit-power small-scale fading (E[|h_small|^2] ~= 1) and then apply path-loss amplitude
h_small = zeros(Ns,1);
% for reproducibility set a RNG seed if desired: rng(1);

for n = 1:Ns
    Kval = Klin_time(n);
    if isLOSonly(n)
        % pure LOS: only deterministic phasor with Doppler phase, amplitude = 1 (or shd_lin)
        los_amp = shd_lin(n);   % slow-varying LOS amplitude (linear)
        h_small(n) = los_amp * exp(1j * phi(n));
    else
        % shadowed-Rician: LOS + NLOS
        if useShadow
            los_amp = sqrt( Kval / (Kval + 1) ) * shd_lin(n);
        else
            los_amp = sqrt( Kval / (Kval + 1) );
        end
        nlos_sigma = sqrt( 1 / (2 * (Kval + 1)) );
        % complex Gaussian NLOS (zero-mean, variance 1/(K+1))
        nlos = nlos_sigma * (randn + 1j*randn);
        % apply Doppler phase to both LOS and NLOS (same phase for narrowband path)
        h_small(n) = (los_amp + nlos) * exp(1j * phi(n));
    end
end

% normalize small-scale so its average power ~1 (before path loss)
avg_pow = mean(abs(h_small).^2);
h_small = h_small ./ sqrt(avg_pow + eps);

% ---------------------------
% apply large-scale loss: convert L_large_dB -> linear amplitude multiplier
pl_lin = 10.^(-L_large_dB/20);   % amplitude scale per sample
% Final channel
h_total = pl_lin .* h_small;

% ---------------------------
% optional: return L_large_dB, fd etc (done by function signature)
% End of function
end



%% === CDF LEO channel model ===
[t, h_total, h_small, L_large_dB, fd] = leo_channel_model('T',200,'Nsamples',5000);

% === 系統參數 ===
Pt_dB = 0;                      % 發射功率 (dB)
Pt = 10^(Pt_dB/10);             % 線性
N0_dB = -100;                   % 雜訊功率 (dB)
N0 = 10^(N0_dB/10);

% === 接收 SNR 計算 ===
Pr = abs(h_total).^2 * Pt;      % 接收功率
SNR = Pr ./ N0;                 % 線性 SNR
SNR_dB = 10*log10(SNR);         % 轉 dB

% === 畫 CDF vs SNR ===
figure;
cdfplot(SNR_dB);
xlabel('SNR (dB)');
ylabel('CDF');
grid on;
title('CDF of LEO Channel SNR');



%% BER over your LEO channel with proper RX-SNR scaling (coherent BPSK)

% ===== 模擬參數 =====
Nbits    = 2e5;          % 比特數
EbN0_dB  = 0:5:30;       % 目標「接收端平均」Eb/N0
Tsim     = 1;            % 通道覆蓋的總時間 (s)；不影響正確性，只影響相位變化速度
rng(1);                  % 固定隨機種子，結果可重現

% ===== 產生 LEO 通道（含路徑損耗與 Doppler 相位）=====
[t, h_total, ~, LdB, fd] = leo_channel_model('T', Tsim, 'Nsamples', Nbits);

% 接收端平均通道功率（包含大尺度與小尺度）
chPow        = abs(h_total).^2;
avgChPow     = mean(chPow);             % 這是接收端平均 |h|^2
% 如果你想先觀察「不含大尺度」的純衰落 BER，可改用：
% h_total = h_total / sqrt(avgChPow);   % 把平均功率正規化為 1
% avgChPow = 1;

% ===== 產生 BPSK 訊號 =====
bits = randi([0 1], Nbits, 1);
s    = 2*bits - 1;                      % BPSK: 0->-1, 1->+1  (能量 Es=1 = Eb)

BER  = zeros(length(EbN0_dB),1);

for k = 1:length(EbN0_dB)
    EbN0   = 10^(EbN0_dB(k)/10);

    % ---- 正確加噪方式：以「接收端平均信號功率」為基準 ----
    % 目標平均 Eb/N0：Eb=1, 平均接收功率=avgChPow -> N0 = Eb*avgChPow/EbN0
    % 複數 AWGN：每維方差 = N0/2
    noise_sigma = sqrt( (avgChPow) / (2*EbN0) );
    n = noise_sigma * (randn(Nbits,1) + 1j*randn(Nbits,1));

    % ---- 通道傳輸 ----
    r = h_total .* s + n;

    % ---- 相干檢測（完美 CSI）：一拍匹配濾波，不做除法以避免小增益爆噪 ----
    z = conj(h_total) .* r;             % = |h|^2 * s + conj(h)*n

    % ---- 判決 ----
    bits_hat = real(z) > 0;

    % ---- BER ----
    BER(k) = mean(bits_hat ~= bits);
end

% ===== 繪圖 =====
figure;
semilogy(EbN0_dB, BER, 'o-', 'LineWidth',1.5);
grid on;
xlabel('E_b/N_0 at RX (dB)');
ylabel('BER');
title('Coherent BPSK over LEO channel');

%% 測試 LEO channel model

% === 呼叫你的 channel model ===
[t, h_total, h_small, LdB, fd] = leo_channel_model('T',200,'Nsamples',2000);

%% 1. 大尺度損耗 (FSPL + shadowing)
figure;
plot(t, LdB, 'LineWidth',1.5); grid on;
xlabel('Time (s)'); ylabel('Large-scale Loss (dB)');
title('Large-scale Path Loss vs Time');

%% 2. Doppler 頻移
figure;
plot(t, fd/1e3, 'LineWidth',1.5); grid on;
xlabel('Time (s)'); ylabel('Doppler Shift (kHz)');
title('Instantaneous Doppler vs Time');


%% 4. 總 channel 振幅
figure;
plot(t, 20*log10(abs(h_total)),'LineWidth',1.2); grid on;
xlabel('Time (s)'); ylabel('|h_{total}| (dB)');
title('Effective Channel Magnitude vs Time');


%% 額外檢查：平均功率
disp('平均功率 (h_{small}):');
disp(mean(abs(h_small).^2));
